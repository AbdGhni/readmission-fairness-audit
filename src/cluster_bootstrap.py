"""Patient-level (cluster) bootstrap for the key comparisons, from the saved
test predictions. The test split is rebuilt with the same seeds as audit.py
to recover each row's patient, so no identifier is stored in results/.

Outputs results/cluster_bootstrap.json:
- per-group TPR and AUROC intervals resampling patients, not encounters;
- the TPR and AUROC difference between age 40-59 and 80+;
- the same for African American vs Caucasian.

Usage: python src/cluster_bootstrap.py
"""
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from prepare import load

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / "results"
d, _ = load(ROOT / "data/diabetic_data.csv")
_, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(d, groups=d.patient_nbr))
test = d.iloc[te_idx].reset_index(drop=True)
pred = pd.read_csv(R / "test_predictions_lightgbm.csv")
assert len(pred) == len(test) and (pred.y.values == test.y.values).all()
assert (pred.age_band.values == test.age_band.values).all()
thr = float(np.load(R / "test_predictions_lightgbm.npz")["thr"])
df = pred.assign(patient=test.patient_nbr.values, flag=pred.p >= thr)

patients = df.patient.unique()
rows_of = df.groupby("patient").indices
rng = np.random.RandomState(0)
N = 1000
draws = []
for _ in range(N):
    pick = rng.choice(patients, len(patients), replace=True)
    draws.append(np.concatenate([rows_of[p] for p in pick]))


def tpr(s):
    return s.flag[s.y == 1].mean()


def auroc(s):
    return roc_auc_score(s.y, s.p)


groups = {("age_band", g): None for g in ["<40", "40-59", "60-79", "80+"]}
groups.update({("gender", g): None for g in ["Female", "Male"]})
groups.update({("race_group", g): None for g in ["AfricanAmerican", "Caucasian", "Hispanic", "Asian", "Other", "Unknown"]})
contrasts = {"age 40-59 minus 80+": (("age_band", "40-59"), ("age_band", "80+")),
             "Caucasian minus AfricanAmerican": (("race_group", "Caucasian"), ("race_group", "AfricanAmerican")),
             "Female minus Male": (("gender", "Female"), ("gender", "Male"))}

boot = {k: {"tpr": [], "auroc": []} for k in groups}
for ix in draws:
    s = df.iloc[ix]
    for (attr, g) in groups:
        sg = s[s[attr] == g]
        if sg.y.sum() >= 2 and (sg.y == 0).sum() >= 2:
            boot[(attr, g)]["tpr"].append(tpr(sg))
            boot[(attr, g)]["auroc"].append(auroc(sg))

ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
out = {"n_patients_test": int(len(patients)), "n_encounters_test": int(len(df)), "n_bootstrap": N,
       "threshold": thr, "groups": {}, "contrasts": {}}
for (attr, g), b in boot.items():
    s = df[df[attr] == g]
    out["groups"][f"{attr}={g}"] = {"tpr": float(tpr(s)), "tpr_ci95": ci(b["tpr"]),
                                    "auroc": float(auroc(s)), "auroc_ci95": ci(b["auroc"])}
for name, (a, b) in contrasts.items():
    for m in ["tpr", "auroc"]:
        assert len(boot[a][m]) == len(boot[b][m]) == N
        diff = np.array(boot[a][m]) - np.array(boot[b][m])
        out["contrasts"][f"{name}, {m}"] = {
            "estimate": out["groups"][f"{a[0]}={a[1]}"][m] - out["groups"][f"{b[0]}={b[1]}"][m],
            "ci95": ci(diff)}
with open(R / "cluster_bootstrap.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out["contrasts"], indent=1))
