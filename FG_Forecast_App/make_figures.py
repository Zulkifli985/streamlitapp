"""Create static figures (PNG) for the presentation from the trained model outputs.

Run after train_model.py:  python make_figures.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "model"
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "FG Raw_Cleaned.csv")
    df["ImportTime"] = pd.to_datetime(df["ImportTime"], dayfirst=True)
    return df

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

m = json.loads((MODEL_DIR / "metrics.json").read_text())
pred = pd.read_csv(MODEL_DIR / "predictions.csv", parse_dates=["ImportTime"])
raw = load_raw()


def save(fig, name):
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1. Tableau-style dashboard replica ------------------------------------------------------------
act, prd = pred["Actual_Result"], pred["Predicted_Result"]
labels = ["PASS", "FAIL"]
cm = pd.crosstab(act, prd).reindex(index=labels, columns=labels, fill_value=0)
tp = cm.loc["PASS", "PASS"]
acc = (act == prd).mean()
prec = tp / cm["PASS"].sum()
rec = tp / cm.loc["PASS"].sum()

fig = plt.figure(figsize=(16, 8.4))
fig.suptitle("Real-Time Logistics Finished Goods DN Forecast Dashboard (Deep Learning, 30% test set)",
             x=0.01, ha="left", fontsize=20, y=0.99)
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.35], hspace=0.35, wspace=0.12, left=0.03, right=0.99, top=0.84, bottom=0.08)

ax = fig.add_subplot(gs[0, 0])
vals = cm.to_numpy()
ax.imshow(np.log10(vals + 1), cmap="GnBu", aspect="auto")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{vals[i, j]:,}", ha="center", va="center", fontsize=18,
                color="white" if vals[i, j] > vals.max() / 10 else "black", weight="bold")
ax.set_xticks([0, 1], labels)
ax.set_yticks([0, 1], labels)
ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")
ax.set_xlabel("Prediction (Result)")
ax.set_ylabel("Actual (Result)")
ax.set_title(f"Confusion Matrix (Count DN)   Grand total = {vals.sum():,}", pad=32)

ax = fig.add_subplot(gs[1, 0])
ax.axis("off")
ax.set_title("Details", fontsize=14)
rows = [("Accuracy", acc), ("Precision (PASS)", prec), ("Recall (PASS)", rec),
        ("ROC-AUC", m["dnn"]["roc_auc"]), ("Recall (FAIL)", m["dnn"]["recall_fail"])]
for k, (name, v) in enumerate(rows):
    y = 0.88 - k * 0.19
    if k % 2:
        ax.add_patch(plt.Rectangle((0, y - 0.08), 1, 0.17, color="#f2f2f2", transform=ax.transAxes))
    ax.text(0.25, y, name, transform=ax.transAxes, ha="center", va="center", fontsize=15)
    ax.text(0.75, y, f"{v:.2%}" if name != "ROC-AUC" else f"{v:.3f}", transform=ax.transAxes,
            ha="center", va="center", fontsize=15)


def weekday_bars(ax, col, colors, title):
    agg = pred.groupby(["Weekday", col]).size().unstack(fill_value=0).reindex(WEEKDAYS).fillna(0)
    p = agg.get("PASS", pd.Series(0, index=WEEKDAYS))
    f = agg.get("FAIL", pd.Series(0, index=WEEKDAYS))
    ax.bar(WEEKDAYS, p, color=colors[1], label="PASS")
    ax.bar(WEEKDAYS, f, bottom=p, color=colors[0], label="FAIL")
    for i, d in enumerate(WEEKDAYS):
        ax.text(i, p[d] / 2, f"{int(p[d]):,}", ha="center", va="center", fontsize=10)
        if f[d]:
            ax.text(i, p[d] + f[d] + 150, f"{int(f[d]):,}", ha="center", va="bottom", fontsize=10, color=colors[0])
    ax.set_title(title, fontsize=14)
    ax.set_ylabel("Count DN")
    ax.legend(loc="upper right", fontsize=9, frameon=False, ncol=2)
    ax.set_ylim(0, max(p + f) * 1.18)


weekday_bars(fig.add_subplot(gs[0, 1]), "Predicted_Result", ["#e15759", "#59a14f"], "Daily DN Forecast")
weekday_bars(fig.add_subplot(gs[1, 1]), "Actual_Result", ["#f28e2b", "#76b7b2"], "Daily DN Actual")
fig.text(0.01, 0.01, f"NOTE: FAIL = Total Process Time >= 24 h (import to Close Loading List). "
         f"PyTorch DNN, decision threshold = {m['threshold']:.2f}. Data {raw['ImportTime'].min():%d %b %Y} - "
         f"{raw['ImportTime'].max():%d %b %Y}.", fontsize=10, color="grey")
save(fig, "dashboard_tableau_style.png")

# 2. ROC + PR ----------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
axs[0].plot(m["roc"]["fpr"], m["roc"]["tpr"], color="#4e79a7", lw=2, label=f"DNN (AUC = {m['dnn']['roc_auc']:.3f})")
axs[0].plot([0, 1], [0, 1], "--", color="grey", label="Random")
axs[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test set)")
axs[0].legend(frameon=False)
axs[1].plot(m["pr"]["recall"], m["pr"]["precision"], color="#e15759", lw=2,
            label=f"DNN (AP = {m['dnn']['pr_auc']:.3f})")
axs[1].axhline(m["split"]["test_fail"] / m["split"]["test"], ls="--", color="grey", label="Base rate")
axs[1].set(xlabel="Recall (FAIL)", ylabel="Precision (FAIL)", title="Precision-recall curve (FAIL class)")
axs[1].legend(frameon=False)
save(fig, "roc_pr.png")

# 3. Histogram + FAIL by date -----------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
for loc, c in [("DCA", "#4e79a7"), ("DCE", "#f28e2b")]:
    axs[0].hist(raw.loc[raw.ShipTo_IFX_Location == loc, "Total Process Time"], bins=np.arange(0, 28, 0.5),
                alpha=0.65, label=loc, color=c)
axs[0].axvline(24, color="red", ls="--", label="24 h target")
axs[0].set(xlabel="Total process time (hours)", ylabel="Count DN", title="Histogram of process time", yscale="log")
axs[0].legend(frameon=False)
fails = raw[raw.Result == "FAIL"].groupby(raw["ImportTime"].dt.date).size()
axs[1].bar(pd.to_datetime(fails.index), fails.values, width=2, color="#e15759")
axs[1].set(title=f"FAIL DNs by import date (total {int(fails.sum())})", ylabel="FAIL DNs")
axs[1].tick_params(axis="x", rotation=30)
save(fig, "eda.png")

# 4. Training history + importance ------------------------------------------------------------
h = pd.DataFrame(m["history"])
imp = pd.DataFrame(m["importance"]).iloc[::-1]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.2]}, layout="constrained")
axs[0].plot(h.epoch, h.train_loss, "o-", label="Train loss")
axs[0].plot(h.epoch, h.val_loss, "o-", label="Validation loss")
axs[0].set(xlabel="Epoch", ylabel="Weighted BCE loss", title="Training history")
axs[0].legend(frameon=False)
axs[1].barh(imp.feature, imp.importance, color="#59a14f")
axs[1].set(title="Permutation importance (drop in PR-AUC)", xlabel="Importance")
axs[1].tick_params(axis="y", labelsize=9)
save(fig, "training_importance.png")

# 5. Daily volume + split ---------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [2, 1]})
daily = raw.groupby([raw["ImportTime"].dt.floor("D"), "ShipTo_IFX_Location"]).size().unstack()
daily.plot(ax=axs[0], lw=1)
axs[0].set(title="Daily DN import volume", xlabel=None, ylabel="DNs per day")
s = m["split"]
axs[1].pie([s["train"], s["test"]], labels=[f"Train 70%\n{s['train']:,}", f"Test 30%\n{s['test']:,}"],
           colors=["#4e79a7", "#f28e2b"], wedgeprops={"width": 0.45}, startangle=90)
axs[1].set_title("Stratified train/test split")
save(fig, "volume_split.png")
print("Figures saved to", FIG)
