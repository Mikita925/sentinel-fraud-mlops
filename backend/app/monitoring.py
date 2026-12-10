"""Production monitoring: data drift (PSI) per feature."""
import numpy as np
import pandas as pd

PSI_ALERT = 0.25   # strong shift: investigate / retrain
PSI_WATCH = 0.10   # moderate shift


def _psi(p_ref, p_new, eps=1e-4):
    p_ref = np.clip(np.asarray(p_ref, float), eps, None)
    p_new = np.clip(np.asarray(p_new, float), eps, None)
    return float(np.sum((p_new - p_ref) * np.log(p_new / p_ref)))


def psi_numeric(ref: pd.Series, new: pd.Series, bins=10):
    ref, new = ref.astype(float), new.astype(float)
    edges = np.unique(np.nanquantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return psi_categorical(ref.fillna(-999).astype(str), new.fillna(-999).astype(str))
    edges[0], edges[-1] = -np.inf, np.inf

    def dist(s):
        counts = pd.cut(s.dropna(), edges, include_lowest=True).value_counts(sort=False).values
        counts = np.append(counts, s.isna().sum())          # "missing" is one more bucket
        return counts / max(len(s), 1)
    return _psi(dist(ref), dist(new))


def psi_categorical(ref: pd.Series, new: pd.Series):
    cats = sorted(set(ref.dropna().astype(str)) | set(new.dropna().astype(str)))
    p_ref = ref.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).values
    p_new = new.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).values
    return _psi(p_ref, p_new)


def level(psi):
    if psi >= PSI_ALERT:
        return "ALERT"
    if psi >= PSI_WATCH:
        return "WATCH"
    return "STABLE"


def drift_report(ref: pd.DataFrame, new: pd.DataFrame, numeric, categorical) -> pd.DataFrame:
    rows = []
    for c in numeric:
        if c in new.columns:
            rows.append((c, "numeric", psi_numeric(ref[c], new[c])))
    for c in categorical:
        if c in new.columns:
            rows.append((c, "categorical", psi_categorical(ref[c], new[c])))
    out = pd.DataFrame(rows, columns=["feature", "type", "psi"])
    out["psi"] = out["psi"].round(4)
    out["level"] = out["psi"].apply(level)
    return out.sort_values("psi", ascending=False).reset_index(drop=True)
