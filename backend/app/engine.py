"""Decision engine: loads the model registered with MLflow and serves it.

Used by the API (main.py). It can be tried without a server:
    from engine import Engine
    e = Engine("../model")
    e.score(e.example("suspicious"))
"""
import csv
import io
import json
import os
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone

import mlflow.sklearn
import numpy as np
import pandas as pd

from monitoring import drift_report

ACTIONS = {
    "APPROVE": "Approve: normal account opening flow",
    "REVIEW": "Review: request additional identity verification",
    "BLOCK": "Block and send to the fraud prevention team",
}


def find_mlmodel(root):
    for r, _, files in os.walk(root):
        if "MLmodel" in files:
            return r
    raise FileNotFoundError(f"No MLflow model (MLmodel file) found under {root}")


class Engine:
    def __init__(self, model_dir, log_dir="./logs"):
        self.path = find_mlmodel(model_dir)
        self.model = mlflow.sklearn.load_model(self.path)
        self.schema = json.load(open(os.path.join(self.path, "schema.json"), encoding="utf-8"))
        self.card = json.load(open(os.path.join(self.path, "model_card.json"), encoding="utf-8"))
        self.reference = pd.read_csv(os.path.join(self.path, "reference.csv"))
        self.order = self.schema["order"]
        self.num = list(self.schema["numeric"])
        self.cat = list(self.schema["categorical"])
        pol = self.card["policy"]
        self.t_review, self.t_block = pol["review_threshold"], pol["block_threshold"]
        self.version = f'{self.card["name"]} · {self.card["champion_model"]} · {self.card["data"]["data_version"]}'
        # "Typical" values (training median / mode) used to explain decisions
        self.typical = {c: v["median"] for c, v in self.schema["numeric"].items()}
        self.typical.update({c: v["mode"] for c, v in self.schema["categorical"].items()})
        self.log_dir = log_dir
        self.started = time.time()
        self.latencies = deque(maxlen=500)
        self.counter = {"scored": 0, "batches": 0, "errors": 0, "APPROVE": 0, "REVIEW": 0, "BLOCK": 0}
        self._lock = threading.Lock()

    # ---------- validation ----------
    def to_frame(self, rows):
        df = pd.DataFrame(rows)
        missing = [c for c in self.order if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {', '.join(missing)}")
        df = df[self.order].copy()
        for c in self.num:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            nullable = self.schema["numeric"][c]["nullable"]
            if not nullable and df[c].isna().any():
                raise ValueError(f"'{c}' must be numeric")
            if nullable:
                df.loc[df[c] < 0, c] = np.nan   # same treatment as the prep step
        for c in self.cat:
            df[c] = df[c].astype(str)
            bad = sorted(set(df[c]) - set(self.schema["categorical"][c]["values"]))
            if bad:
                raise ValueError(f"'{c}' has invalid values: {bad}. "
                                 f"Valid: {self.schema['categorical'][c]['values']}")
        return df

    # ---------- decision ----------
    def decide(self, score):
        if score >= self.t_block:
            return "BLOCK"
        if score >= self.t_review:
            return "REVIEW"
        return "APPROVE"

    def explain(self, row: pd.DataFrame, score: float, top=5):
        """How much the score would change if each feature had a typical value (substitution)."""
        variants = pd.concat([row] * len(self.order), ignore_index=True)
        for i, c in enumerate(self.order):
            variants.at[i, c] = self.typical[c]
        alt = self.model.predict_proba(variants[self.order])[:, 1]
        effects = []
        for c, s_alt in zip(self.order, alt):
            v = row.iloc[0][c]
            effects.append({"feature": c,
                            "description": (self.schema["numeric"].get(c) or self.schema["categorical"][c])["description"],
                            "value": None if pd.isna(v) else (v if isinstance(v, str) else float(v)),
                            "typical_value": self.typical[c],
                            "effect": round(score - float(s_alt), 5)})
        effects.sort(key=lambda e: abs(e["effect"]), reverse=True)
        return effects[:top]

    def score(self, application: dict, explain=True):
        t0 = time.perf_counter()
        df = self.to_frame([application])
        score = float(self.model.predict_proba(df)[:, 1][0])
        decision = self.decide(score)
        out = {
            "id": uuid.uuid4().hex[:10],
            "score": round(score, 5),
            "relative_risk": round(score / max(self.t_review, 1e-9), 2),
            "decision": decision,
            "action": ACTIONS[decision],
            "thresholds": {"review": round(self.t_review, 5), "block": round(self.t_block, 5)},
            "model": self.version,
        }
        if explain:
            out["reasons"] = self.explain(df, score)
        ms = (time.perf_counter() - t0) * 1000
        out["latency_ms"] = round(ms, 1)
        with self._lock:
            self.latencies.append(ms)
            self.counter["scored"] += 1
            self.counter[decision] += 1
        self._log([{**{"id": out["id"], "timestamp": datetime.now(timezone.utc).isoformat(),
                       "score": out["score"], "decision": decision}, **application}])
        return out

    def score_batch(self, df_in: pd.DataFrame):
        df = self.to_frame(df_in.to_dict("records"))
        scores = self.model.predict_proba(df)[:, 1]
        res = df_in.copy()
        res.insert(0, "score", np.round(scores, 5))
        res.insert(1, "decision", [self.decide(s) for s in scores])
        res = res.sort_values("score", ascending=False).reset_index(drop=True)
        counts = res["decision"].value_counts().reindex(list(ACTIONS), fill_value=0).to_dict()
        extra = {}
        if "fraud_bool" in res.columns:
            y = res["fraud_bool"].astype(int)
            flagged = res["decision"] != "APPROVE"
            extra = {"actual_frauds": int(y.sum()),
                     "frauds_caught": int((flagged & (y == 1)).sum()),
                     "recall": round(float(flagged[y == 1].mean()), 4) if y.sum() else None,
                     "fpr": round(float(flagged[y == 0].mean()), 4)}
        with self._lock:
            self.counter["batches"] += 1
        return res, {"rows": len(res), "decisions": {k: int(v) for k, v in counts.items()}, **extra}

    def drift(self, df_new: pd.DataFrame):
        df = df_new.copy()
        for c in self.num:
            if c in df.columns and self.schema["numeric"][c]["nullable"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
                df.loc[df[c] < 0, c] = np.nan
        rep = drift_report(self.reference, df, self.num, self.cat)
        status = "ALERT" if (rep["level"] == "ALERT").any() else (
            "WATCH" if (rep["level"] == "WATCH").any() else "STABLE")
        return {"status": status, "rows": len(df), "features": rep.to_dict("records")}

    # ---------- operations ----------
    def example(self, kind="legitimate"):
        ref = self.reference
        y = ref["fraud_bool"] if "fraud_bool" in ref.columns else pd.Series(0, index=ref.index)
        base = ref[y == (1 if kind == "suspicious" else 0)]
        if base.empty:
            base = ref
        scores = self.model.predict_proba(base[self.order])[:, 1]
        i = int(np.argmax(scores)) if kind == "suspicious" else int(np.argmin(np.abs(scores - np.median(scores))))
        row = base.iloc[i][self.order].to_dict()
        return {k: (None if (not isinstance(v, str) and pd.isna(v)) else (v if isinstance(v, str) else float(v)))
                for k, v in row.items()}

    def health(self):
        lat = np.array(self.latencies) if self.latencies else np.array([0.0])
        return {"status": "ok", "model": self.version,
                "uptime_min": round((time.time() - self.started) / 60, 1),
                "latency_p50_ms": round(float(np.percentile(lat, 50)), 1),
                "latency_p95_ms": round(float(np.percentile(lat, 95)), 1),
                **self.counter}

    def _log(self, rows):
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            path = os.path.join(self.log_dir, "predictions.csv")
            new = not os.path.exists(path)
            with self._lock, open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                if new:
                    w.writeheader()
                w.writerows(rows)
        except OSError as e:  # read-only disk (e.g. some App Service plans): never stop the service
            print("Could not write the prediction log:", e)


def read_csv(content: bytes) -> pd.DataFrame:
    text = content.decode("utf-8-sig")
    first = text.split("\n", 1)[0]
    return pd.read_csv(io.StringIO(text), sep=";" if first.count(";") > first.count(",") else ",")
