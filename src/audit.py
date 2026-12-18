"""Train 30-day readmission models and audit them by race, sex and age band.

Split: by patient (patient_nbr), 60% train / 20% validation / 20% test, so no
patient appears in two splits. The validation split sets the decision threshold
(flag the 20% highest-risk encounters, as a care-management programme with a
fixed capacity would) and fits the post-processing; every reported number is on
the test split.

Usage: python src/audit.py
"""
import json
import pathlib
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prepare import load, NUMERIC, CATEGORICAL

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SEED = 42
FLAG_RATE = 0.20
N_BOOT = 500

d, info = load(ROOT / "data/diabetic_data.csv")
g1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
trval_idx, te_idx = next(g1.split(d, groups=d.patient_nbr))
trval, test = d.iloc[trval_idx], d.iloc[te_idx]
g2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
tr_idx, va_idx = next(g2.split(trval, groups=trval.patient_nbr))
train, val = trval.iloc[tr_idx], trval.iloc[va_idx]
assert not set(train.patient_nbr) & set(test.patient_nbr)
assert not set(val.patient_nbr) & set(test.patient_nbr)
info.update({"n_train": len(train), "n_val": len(val), "n_test": len(test),
             "test_readmit_rate": float(test.y.mean())})


def make_lr(cats):
    pre = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                             ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cats)])
    return make_pipeline(pre, LogisticRegression(max_iter=2000, C=1.0))


def fit_lgb(cats):
    X = lambda df: df[NUMERIC + cats].astype({c: "category" for c in cats})
    Xtr, Xva = X(train), X(val)
    for c in cats:
        Xva[c] = Xva[c].cat.set_categories(Xtr[c].cat.categories)
    m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.02, num_leaves=31, min_child_samples=100,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                           random_state=SEED, verbose=-1)
    m.fit(Xtr, train.y, eval_set=[(Xva, val.y)], eval_metric="auc",
          callbacks=[lgb.early_stopping(100, verbose=False)])

    def predict(df):
        Xd = X(df)
        for c in cats:
            Xd[c] = Xd[c].cat.set_categories(Xtr[c].cat.categories)
        return m.predict_proba(Xd)[:, 1]
    return predict, m


models = {}
lr = make_lr(CATEGORICAL).fit(train[NUMERIC + CATEGORICAL], train.y)
models["logistic_regression"] = lambda df: lr.predict_proba(df[NUMERIC + CATEGORICAL])[:, 1]
models["lightgbm"], lgb_model = fit_lgb(CATEGORICAL)
models["lightgbm_with_race"], _ = fit_lgb(CATEGORICAL + ["race_group"])


def boot_ci(y, p, fn, n=N_BOOT, seed=0):
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def overall(y, p):
    return {"auroc": float(roc_auc_score(y, p)), "auroc_ci95": boot_ci(y, p, roc_auc_score),
            "auprc": float(average_precision_score(y, p)), "brier": float(brier_score_loss(y, p)),
            "prevalence": float(y.mean())}


def group_table(df, p, flag, attr):
    rows = []
    for g, sub in df.groupby(attr):
        i = df.index.get_indexer(sub.index)
        y, pp, f = sub.y.values, p[i], flag[i]
        pos, neg = y == 1, y == 0
        row = {"attribute": attr, "group": g, "n": int(len(y)), "n_readmitted": int(pos.sum()),
               "observed_rate": float(y.mean()), "mean_predicted_risk": float(pp.mean()),
               "flag_rate": float(f.mean()),
               "tpr": float(f[pos].mean()) if pos.any() else np.nan,
               "fpr": float(f[neg].mean()) if neg.any() else np.nan,
               "ppv": float(y[f].mean()) if f.any() else np.nan}
        if pos.sum() >= 10 and neg.sum() >= 10:
            row["auroc"] = float(roc_auc_score(y, pp))
            lo, hi = boot_ci(y, pp, roc_auc_score, n=300)
            row["auroc_ci95_low"], row["auroc_ci95_high"] = lo, hi
            tp = boot_ci(y, f.astype(float), lambda yy, ff: ff[yy == 1].mean(), n=300)
            row["tpr_ci95_low"], row["tpr_ci95_high"] = tp
        rows.append(row)
    return rows


results = {"data": info, "flag_rate_target": FLAG_RATE, "models": {}}
tables = []
yte = test.y.values
for name, pred in models.items():
    p_va, p_te = pred(val), pred(test)
    thr = float(np.quantile(p_va, 1 - FLAG_RATE))
    flag = p_te >= thr
    results["models"][name] = {"threshold_from_val": thr, "test_flag_rate": float(flag.mean()),
                               **overall(yte, p_te)}
    t = test.reset_index(drop=True)
    for attr in ["race_group", "gender", "age_band"]:
        for r in group_table(t, p_te, flag, attr):
            tables.append({"model": name, **r})
    if name == "lightgbm":
        np.savez(OUT / "test_predictions_lightgbm.npz", p=p_te, y=yte, thr=thr)
        test[["race_group", "gender", "age_band", "y"]].assign(p=p_te) \
            .to_csv(OUT / "test_predictions_lightgbm.csv", index=False)

# Post-processing: race-specific thresholds that equalise the true positive rate
# (equal opportunity), fitted on validation, evaluated on test.
p_va = models["lightgbm"](val)
p_te = models["lightgbm"](test)
thr_global = results["models"]["lightgbm"]["threshold_from_val"]
target_tpr = float((p_va[val.y.values == 1] >= thr_global).mean())
thr_group = {}
for g, sub in val.groupby("race_group"):
    pos = p_va[val.index.get_indexer(sub.index)][sub.y.values == 1]
    thr_group[g] = float(np.quantile(pos, 1 - target_tpr)) if len(pos) >= 20 else thr_global
flag_eo = np.array([p >= thr_group.get(g, thr_global) for p, g in zip(p_te, test.race_group)])
t = test.reset_index(drop=True)
for r in group_table(t, p_te, flag_eo, "race_group"):
    tables.append({"model": "lightgbm_equal_opportunity_thresholds", **r})
results["equal_opportunity"] = {"target_tpr_from_val": target_tpr, "thresholds": thr_group,
                                "groups_with_<20_val_positives_use_global": [g for g, v in thr_group.items()
                                                                             if v == thr_global],
                                "test_flag_rate": float(flag_eo.mean()),
                                "test_overall_tpr": float(flag_eo[yte == 1].mean()),
                                "test_overall_ppv": float(yte[flag_eo].mean())}
flag_g = p_te >= thr_global
results["models"]["lightgbm"]["test_overall_tpr"] = float(flag_g[yte == 1].mean())
results["models"]["lightgbm"]["test_overall_ppv"] = float(yte[flag_g].mean())

imp = pd.Series(lgb_model.booster_.feature_importance("gain"), index=lgb_model.booster_.feature_name())
results["lightgbm_top_features_gain"] = (imp / imp.sum()).sort_values(ascending=False).head(10).round(4).to_dict()

pd.DataFrame(tables).to_csv(OUT / "group_metrics.csv", index=False)
json.dump(results, open(OUT / "audit_summary.json", "w"), indent=2, default=float)
print(json.dumps({k: v for k, v in results.items() if k != "lightgbm_top_features_gain"}, indent=1, default=float))
gm = pd.DataFrame(tables)
cols = ["model", "attribute", "group", "n", "n_readmitted", "observed_rate", "mean_predicted_risk", "flag_rate",
        "tpr", "fpr", "ppv", "auroc"]
print(gm[gm.model.isin(["lightgbm", "lightgbm_equal_opportunity_thresholds"])][cols].round(3).to_string())
