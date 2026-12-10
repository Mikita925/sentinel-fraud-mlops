"""End-to-end API test: trains a tiny model on synthetic data with the right shape
(not the real dataset) only to check that the service loads, validates and answers."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

BACKEND = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(BACKEND, "pipeline", "train"))
from train import CATEGORICAL, NUMERIC  # noqa: E402


def fake(n, month, rng):
    df = pd.DataFrame({c: rng.normal(50, 10, n) for c in NUMERIC})
    for c in ["email_is_free", "phone_home_valid", "phone_mobile_valid", "has_other_cards",
              "foreign_request", "keep_alive_session"]:
        df[c] = rng.integers(0, 2, n)
    df["customer_age"] = rng.choice([20, 30, 40, 50, 60], n)
    df["income"] = rng.choice([0.1, 0.5, 0.9], n)
    df["name_email_similarity"] = rng.random(n)
    for c in CATEGORICAL:
        df[c] = rng.choice(["AA", "AB"], n)
    df["source"] = rng.choice(["INTERNET", "TELEAPP"], n)
    df["fraud_bool"] = (rng.random(n) < 0.05 + 0.4 * (df["name_email_similarity"] < 0.2)).astype(int)
    df["month"] = month
    return df


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2e")
    rng = np.random.default_rng(1)
    for name, month in (("train", 0), ("validation", 1), ("test", 2), ("reference", 0)):
        os.makedirs(tmp / name)
        fake(1500, month, rng).to_csv(tmp / name / "x.csv", index=False)
    env = {**os.environ, "MLFLOW_TRACKING_URI": f"file://{tmp}/mlruns"}
    subprocess.run([sys.executable, os.path.join(BACKEND, "pipeline", "train", "train.py"),
                    "--train", str(tmp / "train"), "--validation", str(tmp / "validation"),
                    "--test", str(tmp / "test"), "--reference", str(tmp / "reference"),
                    "--model", str(tmp / "model"), "--register", "0"], check=True, env=env)
    os.environ["MODEL_DIR"] = str(tmp / "model")
    os.environ["LOG_DIR"] = str(tmp / "logs")
    sys.path.insert(0, os.path.join(BACKEND, "app"))
    from fastapi.testclient import TestClient
    import main
    return TestClient(main.app), tmp


def test_health_and_model_card(client):
    c, _ = client
    assert c.get("/health").json()["status"] == "ok"
    card = c.get("/v1/model").json()
    assert card["champion_model"] in card["comparison"] and len(card["comparison"]) >= 2


def test_score_example(client):
    c, _ = client
    s = c.get("/v1/example/suspicious").json()
    r = c.post("/v1/applications/score", json=s).json()
    assert r["decision"] in {"APPROVE", "REVIEW", "BLOCK"} and 0 <= r["score"] <= 1
    assert len(r["reasons"]) == 5


def test_invalid_category_returns_422(client):
    c, _ = client
    s = c.get("/v1/example/legitimate").json()
    s["device_os"] = "made-up-os"
    assert c.post("/v1/applications/score", json=s).status_code == 422


def test_batch_and_drift(client):
    c, tmp = client
    content = open(tmp / "test" / "x.csv", "rb").read()
    r = c.post("/v1/applications/batch", files={"file": ("x.csv", content)}).json()
    assert r["summary"]["rows"] == 1500 and "recall" in r["summary"]
    d = c.post("/v1/monitoring/drift", files={"file": ("x.csv", content)}).json()
    assert d["status"] in {"STABLE", "WATCH", "ALERT"} and "performance" in d


def test_web_is_served(client):
    c, _ = client
    r = c.get("/app/")
    assert r.status_code == 200 and "Sentinel" in r.text
