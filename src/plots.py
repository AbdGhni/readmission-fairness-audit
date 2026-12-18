"""Figures from results/group_metrics.csv and the saved test predictions."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / "results"
g = pd.read_csv(R / "group_metrics.csv")
g = g[g.model == "lightgbm"]
S = json.load(open(R / "audit_summary.json"))["models"]["lightgbm"]
OVERALL = {"auroc": S["auroc"], "tpr": S["test_overall_tpr"]}
CB = json.load(open(R / "cluster_bootstrap.json"))["groups"]  # patient-level intervals

fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
order = [("age_band", ["<40", "40-59", "60-79", "80+"]), ("gender", ["Female", "Male"]),
         ("race_group", ["AfricanAmerican", "Asian", "Caucasian", "Hispanic", "Other", "Unknown"])]
labels, rows = [], []
for attr, groups in order:
    for grp in groups:
        r = g[(g.attribute == attr) & (g.group == grp)].iloc[0].copy()
        cb = CB[f"{attr}={grp}"]
        r["auroc_ci95_low"], r["auroc_ci95_high"] = cb["auroc_ci95"]
        r["tpr_ci95_low"], r["tpr_ci95_high"] = cb["tpr_ci95"]
        labels.append(f"{grp} (n={r.n:,})")
        rows.append(r)
y = np.arange(len(rows))[::-1]
for ax, (m, lo, hi, title) in zip(axes, [("auroc", "auroc_ci95_low", "auroc_ci95_high", "AUROC"),
                                         ("tpr", "tpr_ci95_low", "tpr_ci95_high",
                                          "True positive rate at the 20% flag threshold")]):
    v = np.array([r[m] for r in rows])
    err = np.array([[r[m] - r[lo], r[hi] - r[m]] for r in rows]).T
    ax.errorbar(v, y, xerr=err, fmt="o", color="black", ecolor="grey", capsize=3)
    ax.axvline(OVERALL[m], color="red", ls=":", lw=1, label="whole test split")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.3)
axes[1].legend(fontsize=8, loc="lower right")
axes[0].set_yticks(y)
axes[0].set_yticklabels(labels, fontsize=8)
fig.suptitle("LightGBM, 30-day readmission, test split, 95% patient-level bootstrap intervals", fontsize=10)
fig.tight_layout()
fig.savefig(R / "group_auroc_tpr.png", dpi=150)

z = pd.read_csv(R / "test_predictions_lightgbm.csv")
fig, ax = plt.subplots(figsize=(5, 5))
for grp in ["<40", "40-59", "60-79", "80+"]:
    s = z[z.age_band == grp]
    s = s.assign(bin=pd.qcut(s.p, 10, labels=False, duplicates="drop"))
    c = s.groupby("bin").agg(pred=("p", "mean"), obs=("y", "mean"))
    ax.plot(c.pred, c.obs, "o-", ms=3, label=grp)
ax.plot([0, 0.6], [0, 0.6], "k--", lw=1)
ax.set_xlabel("mean predicted risk (decile)")
ax.set_ylabel("observed 30-day readmission rate")
ax.set_title("Calibration by age band (test)", fontsize=10)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(R / "calibration_by_age.png", dpi=150)
print("ok")
