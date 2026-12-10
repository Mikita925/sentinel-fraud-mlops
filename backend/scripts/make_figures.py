"""Build the README charts from the real results of the local pipeline.

Run first:  python backend/scripts/train_local.py
Usage:      python backend/scripts/make_figures.py      -> docs/images/*.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(BACKEND)
sys.path.insert(0, os.path.join(BACKEND, "app"))
sys.path.insert(0, os.path.join(BACKEND, "pipeline", "prep"))
from monitoring import drift_report  # noqa: E402
from prep import clean  # noqa: E402

FIG = os.path.join(ROOT, "docs", "images")
RES = os.path.join(ROOT, "docs", "results")
BLUE, AMBER, GREY, INK = "#2f6db5", "#d98c1f", "#9aa5b1", "#16202e"
LABEL = {"logistic_regression": "Logistic regression", "gradient_boosting": "Gradient boosting",
         "lightgbm": "LightGBM"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.titleweight": "bold", "axes.titlesize": 11,
                     "axes.grid": True, "grid.color": "#e6e9ee", "axes.axisbelow": True})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=160)
    plt.close(fig)
    print("figure:", name)


def labels(ax, bars, fmt="{:.1f}%"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8.5, color=INK, xytext=(0, 2), textcoords="offset points")


def main():
    os.makedirs(FIG, exist_ok=True)
    df = clean(pd.read_csv(os.path.join(BACKEND, "data", "Base.csv")))
    v1 = json.load(open(os.path.join(BACKEND, "outputs", "v1", "model", "model_card.json")))
    v2 = json.load(open(os.path.join(BACKEND, "outputs", "v2", "model", "model_card.json")))
    cc = json.load(open(os.path.join(RES, "champion_challenger.json")))

    # 1. Fraud rate by month
    g = df.groupby("month")["fraud_bool"].mean()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    labels(ax, ax.bar([f"month {m}" for m in g.index], 100 * g, color=BLUE, width=0.6), "{:.2f}%")
    ax.set_title("Fraud rate by application month (BAF Base, 1M applications)")
    ax.set_ylabel("% fraudulent applications")
    ax.set_ylim(0, 1.75)
    save(fig, "fraud_by_month.png")

    # 2. Champion vs challengers (v2)
    comp = v2["comparison"]
    names = list(comp)
    x = range(len(names))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    labels(ax, ax.bar([i - 0.18 for i in x], [100 * comp[n]["validation"]["recall"] for n in names], 0.34,
                      color=GREY, label="Validation (month 5)"))
    labels(ax, ax.bar([i + 0.18 for i in x], [100 * comp[n]["test"]["recall"] for n in names], 0.34,
                      color=BLUE, label="Test (months 6-7)"))
    ax.set_xticks(list(x), [LABEL[n] + (" ★" if n == v2["champion_model"] else "") for n in names])
    ax.set_ylabel("% of frauds caught (recall)")
    ax.set_ylim(0, 75)
    ax.set_title("Frauds caught with the 5% false-positive threshold")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "model_comparison.png")

    # 3. Old model (v1) month by month
    pm = v1["comparison"][v1["champion_model"]]["test_by_month"]
    months = sorted(pm, key=int)
    xs = [f"month {m}" for m in months]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(xs, [100 * pm[m]["recall"] for m in months], "-o", color=BLUE, lw=2, label="Frauds caught (recall)")
    ax.plot(xs, [100 * pm[m]["fpr"] for m in months], "-o", color=AMBER, lw=2, label="Legitimate flagged (FPR)")
    ax.axhline(5, color=AMBER, ls="--", lw=1)
    ax.text(1.5, 7.5, "FPR target 5%", ha="center", color=INK, fontsize=8.5)
    for m, xm in zip(months, xs):
        for k in ("recall", "fpr"):
            ax.annotate(f"{100 * pm[m][k]:.1f}", (xm, 100 * pm[m][k]), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_ylim(0, 60)
    ax.set_ylabel("%")
    ax.set_title("Model v1 (trained on months 0-3) in production, month by month")
    ax.legend(frameon=False, loc="center right")
    save(fig, "v1_month_by_month.png")

    # 4. Champion/challenger between versions
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    labels(ax, ax.bar([-0.18, 0.82], [100 * cc["v1"]["recall"], 100 * cc["v1"]["recall_at_fpr5"]], 0.34,
                      color=GREY, label="v1 · months 0-3"))
    labels(ax, ax.bar([0.18, 1.18], [100 * cc["v2"]["recall"], 100 * cc["v2"]["recall_at_fpr5"]], 0.34,
                      color=BLUE, label="v2 · months 0-5 (retrained)"))
    ax.set_xticks([0, 1], ["Each with its own threshold", "Both at 5% FPR"])
    ax.set_ylim(0, 75)
    ax.set_ylabel("% of frauds caught, months 6-7")
    ax.set_title("Champion/challenger: v1 vs v2 on the most recent months")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "champion_challenger.png")

    # 5. Drift: month 7 vs the v2 training reference
    ref = pd.read_csv(os.path.join(BACKEND, "outputs", "v2", "model", "reference.csv"))
    sch = json.load(open(os.path.join(BACKEND, "outputs", "v2", "model", "schema.json")))
    rep = drift_report(ref, df[df["month"] == 7], list(sch["numeric"]), list(sch["categorical"])).head(12)
    col = {"ALERT": "#c0392b", "WATCH": AMBER, "STABLE": "#1f9d6b"}
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.barh(rep["feature"][::-1], rep["psi"][::-1], color=[col[n] for n in rep["level"][::-1]])
    for i, (p, n) in enumerate(zip(rep["psi"][::-1], rep["level"][::-1])):
        ax.text(p + 0.03, i, f"{p:.2f} {n.lower()}", va="center", fontsize=8)
    ax.axvline(0.25, color=INK, ls=":", lw=1)
    ax.set_xlabel("PSI (month 7 vs training) · > 0.25 = alert")
    ax.set_title("Data drift: velocity features change every month")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, rep["psi"].max() * 1.3)
    save(fig, "drift_psi.png")
    rep.to_csv(os.path.join(RES, "drift_psi_month7.csv"), index=False)

    # 6. Fairness by age
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    labels(ax, ax.bar([i - 0.18 for i in x], [100 * comp[n]["test"]["fpr_under_50"] for n in names], 0.34,
                      color=BLUE, label="Under 50"))
    labels(ax, ax.bar([i + 0.18 for i in x], [100 * comp[n]["test"]["fpr_50_plus"] for n in names], 0.34,
                      color=AMBER, label="50 or older"))
    ax.set_xticks(list(x), [f"{LABEL[n]}\nratio {comp[n]['test']['fairness_fpr_ratio']}" for n in names])
    ax.set_ylabel("% of legitimate flagged (FPR)")
    ax.set_ylim(0, 18)
    ax.set_title("Fairness by age on the test months (6-7)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fairness_age.png")


if __name__ == "__main__":
    main()
