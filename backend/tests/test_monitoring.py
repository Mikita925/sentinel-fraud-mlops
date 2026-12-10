import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
from monitoring import drift_report, level, psi_categorical, psi_numeric  # noqa: E402

rng = np.random.default_rng(0)


def test_psi_same_distribution_is_zero():
    s = pd.Series(rng.normal(size=5000))
    assert psi_numeric(s, s) < 1e-6


def test_psi_detects_shift():
    a, b = pd.Series(rng.normal(0, 1, 5000)), pd.Series(rng.normal(1.5, 1, 5000))
    assert level(psi_numeric(a, b)) == "ALERT"


def test_categorical_psi_and_report():
    a = pd.Series(["x"] * 90 + ["y"] * 10)
    b = pd.Series(["x"] * 50 + ["y"] * 50)
    assert psi_categorical(a, b) > 0.25
    rep = drift_report(pd.DataFrame({"n": rng.normal(size=100), "c": a}),
                       pd.DataFrame({"n": rng.normal(size=100), "c": b}), ["n"], ["c"])
    assert list(rep.columns) == ["feature", "type", "psi", "level"] and rep.iloc[0]["feature"] == "c"
