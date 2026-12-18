"""Cleaning and feature engineering for the UCI 'Diabetes 130-US hospitals
(1999-2008)' dataset (Strack et al., 2014).

Outcome: readmission within 30 days (readmitted == '<30').
Exclusions: encounters ending in death or hospice (cannot be readmitted), and
the 3 encounters with unknown gender.
"""
import numpy as np
import pandas as pd

# discharge_disposition_id: 11 expired; 19/20/21 expired (at home, in a medical facility, place unknown; hospice data); 13/14 hospice
EXCLUDED_DISCHARGE = {11, 13, 14, 19, 20, 21}
AGE_ORDER = ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)", "[50-60)", "[60-70)", "[70-80)",
             "[80-90)", "[90-100)"]
DRUGS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
         "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
         "troglitazone", "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin",
         "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]


def icd9_group(code):
    """Strack et al. 2014 grouping of the primary diagnosis (ICD-9)."""
    if pd.isna(code) or code == "?":
        return "Missing"
    c = str(code)
    if c.startswith(("V", "E")):
        return "Other"
    v = float(c)
    if 390 <= v <= 459 or v == 785:
        return "Circulatory"
    if 460 <= v <= 519 or v == 786:
        return "Respiratory"
    if 520 <= v <= 579 or v == 787:
        return "Digestive"
    if int(v) == 250:
        return "Diabetes"
    if 800 <= v <= 999:
        return "Injury"
    if 710 <= v <= 739:
        return "Musculoskeletal"
    if 580 <= v <= 629 or v == 788:
        return "Genitourinary"
    if 140 <= v <= 239:
        return "Neoplasms"
    return "Other"


def age_band(a):
    i = AGE_ORDER.index(a)
    return "<40" if i < 4 else ("40-59" if i < 6 else ("60-79" if i < 8 else "80+"))


def load(path="data/diabetic_data.csv"):
    d = pd.read_csv(path, na_values="?", low_memory=False)
    n0 = len(d)
    d = d[~d.discharge_disposition_id.isin(EXCLUDED_DISCHARGE)]
    d = d[d.gender != "Unknown/Invalid"].copy()
    d["y"] = (d.readmitted == "<30").astype(int)
    d["race_group"] = d.race.fillna("Unknown")
    d["age_band"] = d.age.map(age_band)
    d["age_ord"] = d.age.map(AGE_ORDER.index)
    d["diag1_group"] = d.diag_1.map(icd9_group)
    d["diag2_group"] = d.diag_2.map(icd9_group)
    d["diag3_group"] = d.diag_3.map(icd9_group)
    top_spec = d.medical_specialty.value_counts().index[:10]
    d["specialty"] = np.where(d.medical_specialty.isin(top_spec), d.medical_specialty, "Other/Missing")
    d["n_drug_changes"] = sum((d[c].isin(["Up", "Down"])).astype(int) for c in DRUGS)
    d["n_drugs_used"] = sum((d[c] != "No").astype(int) for c in DRUGS)
    d["prior_visits"] = d.number_outpatient + d.number_emergency + d.number_inpatient
    for c in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
        d[c] = d[c].astype(str)
    info = {"n_raw": n0, "n_after_exclusions": len(d), "n_patients": int(d.patient_nbr.nunique()),
            "readmit_30d_rate": float(d.y.mean())}
    return d, info


NUMERIC = ["age_ord", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
           "n_drug_changes", "n_drugs_used", "prior_visits"]
CATEGORICAL = ["gender", "admission_type_id", "discharge_disposition_id", "admission_source_id",
               "diag1_group", "diag2_group", "diag3_group", "specialty", "max_glu_serum", "A1Cresult",
               "insulin", "metformin", "change", "diabetesMed"]
SENSITIVE = ["race_group"]
