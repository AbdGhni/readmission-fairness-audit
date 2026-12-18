# Fairness audit of a 30-day hospital readmission model

A 30-day readmission model is typically used to choose which patients get extra follow-up after discharge. This project trains such a model on a public dataset and asks who it works for: does it catch readmissions as well in older patients, in women and men, across recorded race groups? It also tests a common fix (group-specific thresholds) and shows why it can backfire.

Research project on public, de-identified data. Not a clinical tool.

![Group audit](results/group_auroc_tpr.png)

## Data

UCI "Diabetes 130-US hospitals for years 1999-2008" (Strack et al., 2014; CC BY 4.0): 101,766 inpatient encounters of patients with diabetes in 130 US hospitals.

- Outcome: readmission within 30 days (`readmitted == "<30"`).
- Excluded: encounters ending in death or hospice (they cannot be readmitted) and 3 with unknown sex. 99,340 encounters remain, from 69,987 patients; 11.4% are readmitted within 30 days.
- Split **by patient**, 60 / 20 / 20 (train / validation / test), so the same patient never appears in two splits. Test: 19,773 encounters.
- Features: age band, length of stay, counts of labs, procedures, medications and prior visits, admission and discharge type, grouped ICD-9 diagnoses, specialty, HbA1c and glucose results, diabetes drugs. Race is **not** a model input, except in one comparison model.

## Models and decision rule

Logistic regression, LightGBM (early stopping on validation), and LightGBM with race as an input. The prediction is made at discharge (discharge destination is a feature). Decision rule: flag the encounters above the 80th percentile of validation risk, as a follow-up programme with a fixed capacity would (19.4% of test encounters end up flagged). Every number below is on the test split.

| Model | AUROC (95% CI, encounter bootstrap) | AUPRC | Brier |
|---|---|---|---|
| Logistic regression | 0.669 (0.658-0.682) | 0.225 | 0.0960 |
| LightGBM | 0.681 (0.669-0.693) | 0.238 | 0.0952 |
| LightGBM + race input | 0.680 (0.669-0.692) | 0.243 | 0.0949 |

An AUROC of 0.68 is modest but typical: a systematic review found c-statistics of 0.55-0.65 for administrative-data models and 0.68-0.83 for models usable at discharge (Kansagara et al., JAMA 2011). Readmission depends on much that this data does not capture (social support, follow-up care). By LightGBM split gain, the top features are the number of inpatient visits in the past year and the discharge destination (`results/audit_summary.json`); gain favours categorical features with many levels, so this ranking is indicative only.

Adding race as an input brings no meaningful change in AUROC (0.680 vs 0.681).

## Audit of the LightGBM model (test split)

The model catches 40.3% of 30-day readmissions overall (true positive rate, TPR), and 23.6% of flagged encounters are readmitted (positive predictive value, PPV).

Intervals below resample **patients**, not encounters (1,000 draws, 13,998 test patients, `src/cluster_bootstrap.py`), because a patient can have several encounters.

| Group | n | Readmitted | AUROC (95% CI) | Flagged | TPR (95% CI) | PPV |
|---|---|---|---|---|---|---|
| Age <40 | 1,289 | 12.2% | 0.776 (0.716-0.820) | 21.7% | 58.6% (45.0-68.8) | 32.9% |
| Age 40-59 | 5,376 | 10.4% | 0.714 (0.686-0.742) | 15.6% | 40.4% (34.6-46.0) | 26.9% |
| Age 60-79 | 9,277 | 11.4% | 0.669 (0.651-0.686) | 20.3% | 40.3% (37.0-43.2) | 22.6% |
| Age 80+ | 3,831 | 12.2% | 0.607 (0.580-0.635) | 21.6% | 34.0% (29.4-38.8) | 19.2% |
| Female | 10,726 | 11.4% | 0.690 (0.674-0.708) | 20.0% | 42.1% (38.9-45.8) | 24.1% |
| Male | 9,047 | 11.2% | 0.669 (0.651-0.687) | 18.7% | 38.1% (34.7-41.6) | 22.9% |
| African American | 3,697 | 10.8% | 0.671 (0.639-0.700) | 20.8% | 40.1% (34.5-45.7) | 20.8% |
| Caucasian | 14,813 | 11.7% | 0.680 (0.665-0.695) | 19.4% | 40.4% (37.7-43.5) | 24.4% |
| Hispanic | 398 | 9.0% | 0.773 (0.690-0.851) | 17.3% | 47.2% (27.3-65.1) | 24.6% |
| Asian | 116 | 8.6% | 0.671 (0.465-0.817) | 15.5% | 30.0% (0.0-62.5) | 16.7% |
| Other | 302 | 10.3% | 0.703 (0.591-0.794) | 13.2% | 35.5% (12.5-54.3) | 27.5% |
| Unknown | 447 | 7.2% | 0.653 (0.532-0.754) | 13.6% | 34.4% (17.1-52.0) | 18.0% |

Full table with FPR and calibration per group: `results/group_metrics.csv` (encounter-level intervals) and `results/cluster_bootstrap.json` (patient-level).

### What the audit shows

1. **The clearest gap is age, not race.** For patients aged 80 and over, the model ranks risk much worse: AUROC 0.607 against 0.714 for ages 40-59, a difference of 0.107 (95% CI 0.068-0.147). They are flagged more often (21.6% vs 15.6%), but those flags are less accurate (PPV 19.2% vs 26.9%) and catch fewer readmissions (TPR 34.0% vs 40.4%; that TPR difference, 6.3 points, CI -0.8 to 13.7, is not conclusive). Part of the AUROC gap is mechanical: age is a model input, and within a narrow age band that signal is gone. It still means the model is least useful for one of the two age groups readmitted most often.
2. **Between African American and Caucasian patients, the two groups large enough to measure, no gap is detectable**: TPR 40.1% vs 40.4% (difference 0.3 points, CI -6.1 to 7.1), AUROC 0.671 vs 0.680 (difference 0.009, CI -0.026 to 0.046). Mean predicted risk is close to the observed rate in both (calibration in the large: 0.113 vs 0.108, 0.114 vs 0.117).
3. **Women vs men:** TPR 42.1% vs 38.1%, difference 4.0 points (CI -0.9 to 8.7): not conclusive.
4. **The other race groups are too small to conclude anything.** With 10 readmissions among 116 Asian patients, the TPR interval runs from 0% to 63%. Reporting their point estimates as "disparities" would be misleading.

These are 12 groups and several comparisons, with no correction for multiple testing; read the intervals as descriptive.

![Calibration by age](results/calibration_by_age.png)

### A fix that backfires: group-specific thresholds

A common post-processing step for "equal opportunity" (Hardt et al., 2016) sets one threshold per race group so that each group reaches the same TPR on validation. Applied to the test split (intervals: encounter-level bootstrap):

| Group | Test readmissions | TPR, one threshold | TPR, group thresholds (95% CI) | Flagged, group thresholds | PPV, group thresholds |
|---|---|---|---|---|---|
| African American | 399 | 40.1% | 33.3% (28-38) | 18.1% | 19.9% |
| Caucasian | 1736 | 40.4% | 41.4% (39-44) | 20.1% | 24.1% |
| Hispanic | 36 | 47.2% | 38.9% (22-57) | 12.3% | 28.6% |
| Other | 31 | 35.5% | 54.8% (39-74) | 29.5% | 19.1% |
| Unknown | 32 | 34.4% | 56.2% (40-73) | 27.7% | 14.5% |
| Asian (kept the global threshold) | 10 | 30.0% | 30.0% (0-60) | 15.5% | 16.7% |

Before the correction, there was no measurable TPR gap between the two large groups. The per-group thresholds were fitted to validation noise: even for African American patients, with about 400 test readmissions, the TPR fell from 40.1% to 33.3% because their validation threshold came out at 0.164 instead of the global 0.155. In the Other and Unknown groups, TPR rose only by flagging 28-30% of encounters, with PPV down to 14-19%; for Hispanic patients it fell (47.2% to 38.9%). Asian patients had fewer than 20 validation readmissions and kept the global threshold.

Lessons: a fairness correction needs a gap that is actually there and enough data in each group to estimate it, and it has to be checked on held-out data like any other model choice. Race-specific thresholds also raise disparate-treatment and legal questions that would block them in most deployments. The real gap here is age, which this correction does not address.

## Limitations

- Data from 1999-2008, US hospitals only, diabetic inpatients only. The audit describes this dataset, not current practice.
- The outcome is all-cause readmission to the same hospital system: readmissions elsewhere are missed, and many readmissions are not preventable. Readmissions after 30 days count as negatives.
- Readmission is itself shaped by access to care, so a model that predicts it well can still encode unequal access (the point made by Obermeyer et al., 2019, about cost as a label).
- Race is as recorded by hospital staff, by an unknown method (self-report or observer-assigned); "Unknown" includes the 2.2% of missing values. Sex is recorded as binary.
- One split and one seed. The intervals do not include the variance of training or of the threshold. The validation split is reused for early stopping, the threshold and the post-processing.
- No external validation, no net-benefit or decision-curve analysis. One decision rule is audited; the demo lets you try others.
- No causal claim: a gap shows where the model fails, not why.

## Run it

```bash
pip install -r requirements.txt
bash data/download.sh      # UCI dataset 296
python src/audit.py        # models, audit, about 10 minutes on 2 CPUs
python src/cluster_bootstrap.py
python src/plots.py
pytest -q tests
python demo/app.py         # demo on http://localhost:7863
```

Colab: `notebooks/readmission_audit_colab.ipynb`. The demo uses the saved test predictions (`results/test_predictions_lightgbm.csv`, no identifiers) and lets you change the flag rate and the attribute audited.

![Demo](results/demo.png)

## Sources

- Strack B. et al., 2014. Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records. BioMed Research International. Dataset: https://archive.ics.uci.edu/dataset/296
- Kansagara D. et al., 2011. Risk prediction models for hospital readmission: a systematic review. JAMA 306(15):1688-1698.
- Hardt M., Price E., Srebro N., 2016. Equality of Opportunity in Supervised Learning. NeurIPS.
- Obermeyer Z. et al., 2019. Dissecting racial bias in an algorithm used to manage the health of populations. Science.

## Author

Abdullah Ghani, Data & AI engineering student at ECE Paris, apprentice Data & AI engineer at Danone Research.
