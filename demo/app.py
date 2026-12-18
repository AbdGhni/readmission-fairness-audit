"""Gradio demo: change the share of patients flagged for follow-up and see how
detection (TPR), false alarms (FPR) and precision (PPV) change in each group.
Uses the saved test-split predictions of the LightGBM model.

Run from the repository root: python demo/app.py
"""
import pathlib

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
z = pd.read_csv(ROOT / "results/test_predictions_lightgbm.csv")
P_VAL_20 = float(np.load(ROOT / "results/test_predictions_lightgbm.npz")["thr"])  # 80th percentile of validation risk
ATTR = {"Age band": "age_band", "Sex": "gender", "Race (as recorded)": "race_group"}


def audit(flag_pct, attr_label):
    attr = ATTR[attr_label]
    # 20% uses the validation threshold of the audit; other rates use test quantiles.
    thr = P_VAL_20 if flag_pct == 20 else np.quantile(z.p, 1 - flag_pct / 100)
    f = z.p >= thr
    rows = []
    for g, s in z.groupby(attr):
        fs = f[s.index]
        pos = s.y == 1
        rows.append({"group": g, "encounters": len(s), "readmitted": int(pos.sum()),
                     "flagged %": round(100 * fs.mean(), 1),
                     "TPR % (readmissions caught)": round(100 * fs[pos].mean(), 1),
                     "FPR % (false alarms)": round(100 * fs[~pos].mean(), 1),
                     "PPV % (flagged who were readmitted)": round(100 * s.y[fs].mean(), 1) if fs.any() else None})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(df.group.astype(str), df["TPR % (readmissions caught)"], color="#6baed6", edgecolor="black")
    ax.axhline(100 * f[z.y == 1].mean(), color="red", ls=":", label="all patients")
    ax.set_ylabel("TPR (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Readmissions caught when the top {flag_pct}% are flagged", fontsize=10)
    ax.legend(fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
    fig.tight_layout()
    src = "validation split, as in the README" if flag_pct == 20 else "quantile of these test predictions"
    note = (f"Threshold: predicted risk >= {thr:.3f} ({src}). Small groups (n < 500) have wide uncertainty: "
            "see the confidence intervals in the README before drawing conclusions.")
    return df, fig, note


with gr.Blocks(title="Readmission model fairness audit") as app:
    gr.Markdown("# 30-day readmission model: who gets flagged?\n"
                "LightGBM trained on the UCI Diabetes 130-US hospitals dataset (1999-2008). "
                "Test split: 19,773 encounters. Research demo, not a clinical tool.")
    with gr.Row():
        pct = gr.Slider(5, 50, value=20, step=5, label="Share of encounters flagged for follow-up (%)")
        attr = gr.Radio(list(ATTR), value="Age band", label="Audit by")
    table = gr.Dataframe()
    plot = gr.Plot()
    note = gr.Markdown()
    for comp in (pct, attr):
        comp.change(audit, [pct, attr], [table, plot, note])
    app.load(audit, [pct, attr], [table, plot, note])

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7863)
