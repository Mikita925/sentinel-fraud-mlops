"""Run the whole pipeline WITHOUT Azure (to test or develop on your own computer).

It does the same as notebook 1 in Azure ML:
  v1: trains on months 0-2, validates on month 3   ("old" model)
  v2: trains on months 0-4, validates on month 5   (retrained model)
  champion/challenger: compares v1 and v2 on months 6-7 and copies the winner to backend/model

Usage:  python backend/scripts/train_local.py [--compare-only]
"""
import json
import os
import shutil
import subprocess
import sys

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(BACKEND)
sys.path.insert(0, os.path.join(BACKEND, "pipeline", "prep"))
from prep import clean  # noqa: E402

DATA = os.path.join(BACKEND, "data", "Base.csv")
OUT = os.path.join(BACKEND, "outputs")
os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///" + os.path.join(BACKEND, "mlflow.db"))
mlflow.set_experiment("sentinel_account_fraud")
SPLITS = ("train", "validation", "test", "reference")


def run(version, cutoff):
    base = os.path.join(OUT, version)
    paths = {k: os.path.join(base, k) for k in SPLITS + ("model",)}
    io = sum([[f"--{k}", paths[k]] for k in SPLITS], [])
    subprocess.run([sys.executable, os.path.join(BACKEND, "pipeline/prep/prep.py"), "--data", DATA,
                    "--cutoff_month", str(cutoff)] + io, check=True)
    subprocess.run([sys.executable, os.path.join(BACKEND, "pipeline/train/train.py"),
                    "--data_version", f"BAF-Base months 0-{cutoff - 1}", "--model", paths["model"]] + io,
                   check=True)
    return paths["model"]


def evaluate(folder, df):
    model = mlflow.sklearn.load_model(folder)
    card = json.load(open(os.path.join(folder, "model_card.json")))
    schema = json.load(open(os.path.join(folder, "schema.json")))
    s = model.predict_proba(df[schema["order"]])[:, 1]
    y = df["fraud_bool"].values
    alert = s >= card["policy"]["review_threshold"]
    out = {"data_version": card["data"]["data_version"], "champion": card["champion_model"],
           "recall": round(float(alert[y == 1].mean()), 4), "fpr": round(float(alert[y == 0].mean()), 4),
           # fair comparison: recall if both models flagged exactly 5 % of legitimate applications
           "recall_at_fpr5": round(float((s[y == 1] >= np.quantile(s[y == 0], 0.95)).mean()), 4),
           "auc": round(float(roc_auc_score(y, s)), 4), "by_month": {}}
    for month in sorted(df["month"].unique()):
        m = df["month"].values == month
        out["by_month"][int(month)] = {"recall": round(float(alert[m & (y == 1)].mean()), 4),
                                       "fpr": round(float(alert[m & (y == 0)].mean()), 4)}
    return out


def main():
    if not os.path.exists(DATA):
        subprocess.run([sys.executable, os.path.join(BACKEND, "scripts", "download_data.py")], check=True)
    v1, v2 = os.path.join(OUT, "v1", "model"), os.path.join(OUT, "v2", "model")
    if "--compare-only" not in sys.argv:
        v1, v2 = run("v1", 4), run("v2", 6)
    recent = clean(pd.read_csv(DATA)).query("month >= 6")
    res = {"v1": evaluate(v1, recent), "v2": evaluate(v2, recent)}
    # Promotion rule: the version that catches more recent fraud at the same 5 % FPR
    prod = max(("v1", "v2"), key=lambda k: res[k]["recall_at_fpr5"])
    res["production"] = prod
    print(json.dumps(res, indent=1))
    target = os.path.join(BACKEND, "model")
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(v2 if prod == "v2" else v1, target)
    # The web shows this snapshot when no API is connected (GitHub Pages)
    os.makedirs(os.path.join(ROOT, "frontend", "data"), exist_ok=True)
    shutil.copy(os.path.join(target, "model_card.json"), os.path.join(ROOT, "frontend", "data", "model_card.json"))
    os.makedirs(os.path.join(ROOT, "docs", "results"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "docs", "results", "champion_challenger.json"), "w"), indent=1)
    print("Production model:", prod, "->", target)


if __name__ == "__main__":
    main()
