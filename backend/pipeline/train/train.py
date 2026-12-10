"""Pipeline step 2: trains 3 models, picks a champion and registers it with MLflow.

Candidates
  1. logistic_regression - interpretable baseline (what a risk committee understands)
  2. gradient_boosting   - the model from the course tutorial (HistGradientBoosting here,
                           the fast version of GradientBoostingClassifier)
  3. lightgbm            - added model: the one used in the dataset paper

Business metric (same as Jesus et al., 2022): % of fraud caught (recall) when only
5 % of legitimate customers may be flagged (FPR = 5 %). The threshold is set on the
validation month and evaluated on the test months, which the model never saw.

Fairness: false positive rate of applicants aged 50+ divided by that of applicants
under 50 ("predictive equality", also from the paper).

The model is saved together with schema.json, model_card.json and reference.csv,
which the API uses to validate inputs, show the model card and measure drift.
"""
import argparse
import json
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "fraud_bool"
MONTH = "month"
CATEGORICAL = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
NUMERIC = [
    "income", "name_email_similarity", "prev_address_months_count", "current_address_months_count",
    "customer_age", "days_since_request", "intended_balcon_amount", "zip_count_4w", "velocity_6h",
    "velocity_24h", "velocity_4w", "bank_branch_count_8w", "date_of_birth_distinct_emails_4w",
    "credit_risk_score", "email_is_free", "phone_home_valid", "phone_mobile_valid",
    "bank_months_count", "has_other_cards", "proposed_credit_limit", "foreign_request",
    "session_length_in_minutes", "keep_alive_session", "device_distinct_emails_8w",
]
FEATURES = NUMERIC + CATEGORICAL
FPR_REVIEW = 0.05   # enhanced identity verification
FPR_BLOCK = 0.01    # block and send to the fraud team
AGE_GROUP = 50

DESCRIPTIONS = {
    "income": "Annual income of the applicant (decile, 0.1 to 0.9)",
    "name_email_similarity": "Similarity between name and email (0 to 1)",
    "prev_address_months_count": "Months at previous address",
    "current_address_months_count": "Months at current address",
    "customer_age": "Applicant age (rounded to the decade)",
    "days_since_request": "Days since the application was made",
    "intended_balcon_amount": "Initial amount to transfer",
    "zip_count_4w": "Applications from the same zip code in 4 weeks",
    "velocity_6h": "Applications per hour, last 6 h",
    "velocity_24h": "Applications per hour, last 24 h",
    "velocity_4w": "Applications per hour, last 4 weeks",
    "bank_branch_count_8w": "Applications at the same branch in 8 weeks",
    "date_of_birth_distinct_emails_4w": "Distinct emails with the same birth date in 4 weeks",
    "credit_risk_score": "Internal credit risk score",
    "email_is_free": "Free email domain (1 = yes)",
    "phone_home_valid": "Valid home phone (1 = yes)",
    "phone_mobile_valid": "Valid mobile phone (1 = yes)",
    "bank_months_count": "Age of previous account (months)",
    "has_other_cards": "Has other cards with the bank (1 = yes)",
    "proposed_credit_limit": "Proposed credit limit",
    "foreign_request": "Request from another country (1 = yes)",
    "session_length_in_minutes": "Web session length (minutes)",
    "keep_alive_session": "Chose to stay logged in (1 = yes)",
    "device_distinct_emails_8w": "Distinct emails from the same device in 8 weeks",
    "payment_type": "Credit plan type (anonymized)",
    "employment_status": "Employment status (anonymized)",
    "housing_status": "Housing status (anonymized)",
    "source": "Application channel",
    "device_os": "Device operating system",
}


def first_csv(path):
    if os.path.isdir(path):
        return os.path.join(path, sorted(f for f in os.listdir(path) if f.endswith(".csv"))[0])
    return path


def candidates(lr):
    linear_prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    tree_prep = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    models = {
        "logistic_regression": Pipeline([
            ("prep", linear_prep),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "gradient_boosting": Pipeline([
            ("prep", tree_prep),
            ("model", HistGradientBoostingClassifier(learning_rate=lr, max_iter=300, random_state=42)),
        ]),
    }
    try:
        import lightgbm as lgb
        models["lightgbm"] = Pipeline([
            ("prep", tree_prep),
            ("model", lgb.LGBMClassifier(n_estimators=400, learning_rate=lr / 2, num_leaves=31,
                                         min_child_samples=100, subsample=0.8, subsample_freq=1,
                                         colsample_bytree=0.8, random_state=42, verbose=-1)),
        ])
    except ImportError:
        print("lightgbm is not installed: training only 2 models")
    return models


def threshold_at_fpr(y, score, fpr):
    """Threshold that flags exactly `fpr` of the legitimate cases."""
    return float(np.quantile(score[y == 0], 1 - fpr))


def metrics(y, score, threshold, age):
    flagged = score >= threshold
    legit = y == 0
    older = age >= AGE_GROUP
    fpr_older = float(flagged[legit & older].mean())
    fpr_younger = float(flagged[legit & ~older].mean())
    return {
        "auc": round(float(roc_auc_score(y, score)), 4),
        "auc_pr": round(float(average_precision_score(y, score)), 4),
        "recall": round(float(flagged[y == 1].mean()), 4),
        "fpr": round(float(flagged[legit].mean()), 4),
        "precision": round(float(y[flagged].mean()) if flagged.any() else 0.0, 4),
        "alerts_per_1000": round(1000 * float(flagged.mean()), 1),
        "fpr_50_plus": round(fpr_older, 4),
        "fpr_under_50": round(fpr_younger, 4),
        "fairness_fpr_ratio": round(fpr_older / fpr_younger, 2) if fpr_younger > 0 else None,
    }


def schema(df):
    num = {}
    for c in NUMERIC:
        s = df[c].dropna()
        num[c] = {"min": float(s.min()), "max": float(s.max()), "p01": float(s.quantile(.01)),
                  "median": float(s.median()), "p99": float(s.quantile(.99)),
                  "nullable": bool(df[c].isna().any()),
                  "integer": bool((s == s.round()).all()),
                  "description": DESCRIPTIONS[c]}
    cat = {c: {"values": sorted(df[c].dropna().astype(str).unique().tolist()),
               "mode": str(df[c].mode()[0]), "description": DESCRIPTIONS[c]} for c in CATEGORICAL}
    return {"order": FEATURES, "numeric": num, "categorical": cat, "target": TARGET}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--validation", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--learning_rate", type=float, default=0.1)
    p.add_argument("--model_name", default="account_opening_fraud")
    p.add_argument("--data_version", default="BAF-Base")
    p.add_argument("--model", required=True, help="output folder for the champion model")
    p.add_argument("--register", type=int, default=1)
    a = p.parse_args()

    train = pd.read_csv(first_csv(a.train))
    val = pd.read_csv(first_csv(a.validation))
    test = pd.read_csv(first_csv(a.test))
    ref = pd.read_csv(first_csv(a.reference))
    months = {"train": sorted(train[MONTH].unique().tolist()),
              "validation": sorted(val[MONTH].unique().tolist()),
              "test": sorted(test[MONTH].unique().tolist())}
    print("Months:", months)

    active = mlflow.active_run() is not None
    if not active:
        mlflow.start_run()
    mlflow.log_params({"learning_rate": a.learning_rate, "fpr_review": FPR_REVIEW, "fpr_block": FPR_BLOCK,
                       "train_months": str(months["train"]), "validation_month": str(months["validation"]),
                       "test_months": str(months["test"])})

    results, fitted = {}, {}
    for name, model in candidates(a.learning_rate).items():
        t0 = time.time()
        model.fit(train[FEATURES], train[TARGET])
        s_val = model.predict_proba(val[FEATURES])[:, 1]
        s_test = model.predict_proba(test[FEATURES])[:, 1]
        t_review = threshold_at_fpr(val[TARGET].values, s_val, FPR_REVIEW)
        t_block = threshold_at_fpr(val[TARGET].values, s_val, FPR_BLOCK)
        m_val = metrics(val[TARGET].values, s_val, t_review, val["customer_age"].values)
        m_test = metrics(test[TARGET].values, s_test, t_review, test["customer_age"].values)
        by_month = {}
        for month, g in test.assign(_s=s_test).groupby(MONTH):
            mm = metrics(g[TARGET].values, g["_s"].values, t_review, g["customer_age"].values)
            by_month[int(month)] = {k: mm[k] for k in ("recall", "fpr", "auc", "alerts_per_1000")}
            by_month[int(month)]["fraud_rate_%"] = round(100 * float(g[TARGET].mean()), 3)
        results[name] = {"validation": m_val, "test": m_test, "test_by_month": by_month,
                         "review_threshold": t_review, "block_threshold": t_block,
                         "training_seconds": round(time.time() - t0, 1)}
        fitted[name] = model
        for k, v in m_test.items():
            if v is not None:
                mlflow.log_metric(f"{name}_test_{k}", v)
        mlflow.log_metric(f"{name}_validation_recall", m_val["recall"])
        print(f"{name:20s} val_recall={m_val['recall']:.3f} test_recall={m_test['recall']:.3f} "
              f"test_fpr={m_test['fpr']:.3f} auc={m_test['auc']:.3f} fairness={m_test['fairness_fpr_ratio']}")

    # Champion: highest recall on VALIDATION (the test set is never used to choose); ties by AUC
    champion = max(results, key=lambda n: (results[n]["validation"]["recall"], results[n]["validation"]["auc"]))
    print("Champion:", champion)
    mlflow.set_tag("champion_model", champion)
    for k in ("recall", "fpr", "auc", "fairness_fpr_ratio"):
        if results[champion]["test"][k] is not None:
            mlflow.log_metric(f"champion_test_{k}", results[champion]["test"][k])

    card = {
        "name": a.model_name,
        "use_case": "Fraud detection in bank account opening applications",
        "champion_model": champion,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "data": {"source": "Bank Account Fraud Dataset Suite (NeurIPS 2022), Base variant",
                 "data_version": a.data_version, "months": months,
                 "rows": {"train": len(train), "validation": len(val), "test": len(test)},
                 "fraud_rate_%": {"train": round(100 * train[TARGET].mean(), 3),
                                  "validation": round(100 * val[TARGET].mean(), 3),
                                  "test": round(100 * test[TARGET].mean(), 3)}},
        "policy": {"fpr_review": FPR_REVIEW, "fpr_block": FPR_BLOCK,
                   "review_threshold": results[champion]["review_threshold"],
                   "block_threshold": results[champion]["block_threshold"],
                   "decisions": {"APPROVE": "score < review_threshold",
                                 "REVIEW": "review_threshold <= score < block_threshold",
                                 "BLOCK": "score >= block_threshold"}},
        "comparison": results,
        "fairness": {"protected_group": f"age >= {AGE_GROUP}",
                     "metric": "FPR ratio (predictive equality); 1.0 = equal treatment"},
        "versions": {"scikit-learn": sklearn.__version__, "mlflow": mlflow.__version__},
    }

    model = fitted[champion]
    signature = infer_signature(val[FEATURES].head(200), model.predict_proba(val[FEATURES].head(200))[:, 1])
    tmp = os.path.join(tempfile.mkdtemp(), "model")
    extras = ["lightgbm"] if champion == "lightgbm" else None
    mlflow.sklearn.save_model(model, tmp, signature=signature, input_example=val[FEATURES].head(3),
                              extra_pip_requirements=extras)
    json.dump(schema(train), open(os.path.join(tmp, "schema.json"), "w"), indent=1)
    json.dump(card, open(os.path.join(tmp, "model_card.json"), "w"), indent=1)
    ref[FEATURES + [TARGET, MONTH]].to_csv(os.path.join(tmp, "reference.csv"), index=False)

    mlflow.log_artifacts(tmp, "model")
    mlflow.log_dict(card, "model_card.json")
    if a.register:
        try:
            run_id = mlflow.active_run().info.run_id
            reg = mlflow.register_model(f"runs:/{run_id}/model", a.model_name,
                                        tags={"champion": champion, "data": a.data_version})
            print("Registered:", reg.name, "version", reg.version)
        except Exception as e:
            print("Could not register the model (no registry?):", e)

    # In Azure ML the output folder is a mounted path: it cannot be deleted, only filled
    os.makedirs(a.model, exist_ok=True)
    shutil.copytree(tmp, a.model, dirs_exist_ok=True)
    if not active:
        mlflow.end_run()


if __name__ == "__main__":
    main()
