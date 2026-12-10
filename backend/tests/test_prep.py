import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline", "prep"))
from prep import clean, temporal_split  # noqa: E402


def data():
    return pd.DataFrame({"month": [0, 1, 2, 3, 4, 5, 6, 7], "fraud_bool": [0, 1] * 4,
                         "prev_address_months_count": [-1, 5, 3, -1, 2, 2, 2, 2],
                         "intended_balcon_amount": [-0.5, 10, 3, 2, -1, 1, 1, 1],
                         "credit_risk_score": [-10, 5, 3, 2, 1, 1, 1, 1],
                         "device_fraud_count": 0})


def test_negative_means_missing_only_where_documented():
    df = clean(data())
    assert df["prev_address_months_count"].isna().sum() == 2
    assert df["intended_balcon_amount"].isna().sum() == 2
    assert df["credit_risk_score"].min() == -10          # here a negative value is valid
    assert "device_fraud_count" not in df.columns        # constant column dropped


def test_temporal_split_has_no_leakage():
    tr, val, te = temporal_split(clean(data()), 6)
    assert tr["month"].max() == 4 and set(val["month"]) == {5} and te["month"].min() == 6
    assert len(tr) + len(val) + len(te) == 8


def test_invalid_cutoff():
    with pytest.raises(ValueError):
        temporal_split(data(), 1)
