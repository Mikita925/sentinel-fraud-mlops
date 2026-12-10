"""Pipeline step 1: prepare bank account opening applications.

Input  : Base.csv from the Bank Account Fraud Dataset Suite (Jesus et al., 2022),
         1,000,000 applications, 30 features + `month` (0-7) + `fraud_bool`.
Outputs: one CSV per folder
         - train      : months [0, cutoff-2]
         - validation : month  cutoff-1   (used to set the alert threshold)
         - test       : months [cutoff, 7] (out-of-time evaluation)
         - reference  : sample of the training set, used to measure data drift

The split is temporal, as recommended by the dataset paper (train on older months,
evaluate on newer ones), instead of a random split: fraud patterns change over time.

Adapted from the data_prep component of the Azure ML tutorial
(azureml-examples/tutorials/get-started-notebooks), which used a random
train_test_split on the UCI credit card default dataset.
"""
import argparse
import os

import numpy as np
import pandas as pd

TARGET = "fraud_bool"
MONTH = "month"
# Columns where a negative value means "missing" according to the dataset datasheet
NEGATIVE_MEANS_MISSING = [
    "prev_address_months_count", "current_address_months_count", "bank_months_count",
    "session_length_in_minutes", "device_distinct_emails_8w", "intended_balcon_amount",
]
DROP = ["device_fraud_count"]  # constant (always 0) in the Base variant


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=[c for c in DROP if c in df.columns]).copy()
    for c in NEGATIVE_MEANS_MISSING:
        if c in df.columns:
            df[c] = df[c].astype(float)
            df.loc[df[c] < 0, c] = np.nan
    return df


def temporal_split(df: pd.DataFrame, cutoff: int):
    if not 2 <= cutoff <= 7:
        raise ValueError("cutoff_month must be between 2 and 7")
    return df[df[MONTH] <= cutoff - 2], df[df[MONTH] == cutoff - 1], df[df[MONTH] >= cutoff]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Base.csv (file or folder)")
    p.add_argument("--cutoff_month", type=int, default=6)
    p.add_argument("--reference_rows", type=int, default=20000)
    p.add_argument("--train", required=True)
    p.add_argument("--validation", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--reference", required=True)
    a = p.parse_args()

    path = a.data
    if os.path.isdir(path):
        path = os.path.join(path, sorted(f for f in os.listdir(path) if f.endswith(".csv"))[0])
    df = clean(pd.read_csv(path))
    train, val, test = temporal_split(df, a.cutoff_month)

    summary = pd.DataFrame({
        "split": ["train", "validation", "test"],
        "months": [f"0-{a.cutoff_month - 2}", str(a.cutoff_month - 1), f"{a.cutoff_month}-7"],
        "rows": [len(train), len(val), len(test)],
        "fraud_rate_%": [round(100 * x[TARGET].mean(), 3) for x in (train, val, test)],
    })
    print(summary.to_string(index=False))

    try:
        import mlflow
        mlflow.log_param("cutoff_month", a.cutoff_month)
        for _, r in summary.iterrows():
            mlflow.log_metric(f"rows_{r.split}", int(r.rows))
            mlflow.log_metric(f"fraud_pct_{r.split}", float(r["fraud_rate_%"]))
    except Exception as e:  # outside Azure ML there may be no active run: not critical
        print("MLflow not available:", e)

    for folder, data, name in ((a.train, train, "train.csv"), (a.validation, val, "validation.csv"),
                               (a.test, test, "test.csv")):
        os.makedirs(folder, exist_ok=True)
        data.to_csv(os.path.join(folder, name), index=False)
    os.makedirs(a.reference, exist_ok=True)
    train.sample(min(a.reference_rows, len(train)), random_state=42).to_csv(
        os.path.join(a.reference, "reference.csv"), index=False)


if __name__ == "__main__":
    main()
