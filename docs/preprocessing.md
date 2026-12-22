# Preprocessing documentation (Member 1)

## Input schema (raw)
DataFrame with 30 columns in this order: `Time`, `V1`...`V28`, `Amount`. Target: `Class` (not part of the input).

## Split
Day 1 = `Time < 86,400 s` (train): 144,786 rows, 281 frauds. Day 2 = `Time >= 86,400 s` (test): 140,021 rows, 211 frauds.
The boundary is a 24-hour cut. Use `time_split()` from `src/common/data.py`. No shuffling.

## Pipeline: `build_preprocessing_pipeline()` in `src/preprocessing/pipeline.py`
Recommended setting (from the measurements below): `build_preprocessing_pipeline(time_mode="drop", log_amount=False)`
| Raw column | Recommended transformation | Output column |
|---|---|---|
| Time | dropped | none |
| V1..V28 | unchanged | V1..V28 |
| Amount | StandardScaler (no log) | Amount |

Option flags: `time_mode` ("time_of_day" | "raw" | "drop"), `log_amount`, `scale_v`. The code defaults are `time_of_day`, `log_amount=True`, `scale_v=False`, so pass the recommended values explicitly.
All statistics are learned with `fit()` on training data only (tested in the notebook).
The saved model pipeline must be loaded with `src/` importable (it uses functions from this module).

## Measurements (day 1 only, 4 time-ordered folds, PR-AUC)
Logistic Regression with class_weight="balanced", default settings, not tuned.
| Variant | PR-AUC per fold | Mean |
|---|---|---|
| time_of_day + log Amount | 0.724, 0.741, 0.648, 0.776 | 0.723 |
| drop Time | 0.724, 0.743, 0.647, 0.776 | 0.723 |
| no log on Amount | 0.769, 0.760, 0.683, 0.785 | 0.749 |
| scale V1-V28 | 0.730, 0.743, 0.648, 0.777 | 0.724 |

KNN (k=5) on a documented subsample (all frauds + every 5th legitimate row, time order kept):
| Variant | PR-AUC per fold | Mean |
|---|---|---|
| V unscaled | 0.874, 0.776, 0.543, 0.801 | 0.748 |
| V scaled | PENDING | PENDING |

## Decisions
- **Time:** dropping `Time` gives the same score as time-of-day (0.723 vs 0.723), so there is no measured benefit from keeping it. We recommend dropping it. Raw `Time` on day 2 is outside the training range. Share of test rows outside the training range: PENDING.
- **Amount:** removing `log1p` gave a higher PR-AUC in all 4 folds (mean 0.749 vs 0.723) for Logistic Regression. We recommend no log. This is a single model with few frauds, so Member 2 should re-check it with the other models (tree models are not affected by this choice). Skewness before and after `log1p`: PENDING.
- **Scaling V1-V28:** no difference for Logistic Regression (0.724 vs 0.723). For KNN: PENDING.
- **Duplicates:** 1,081 extra duplicate rows (1,062 legitimate, 19 fraud; 550 on day 1, 531 on day 2). Dropping them would remove 19 of the 492 frauds. The fraud share among duplicates is 1.8% (19/1,081), against 0.17% overall. Proposal: keep them in the shared split so everyone evaluates on the same rows, and let Member 2 test dropping them from the training day only.

## Data observations
- Class counts: 284,315 legitimate and 492 fraud. After dropping duplicates: 283,253 and 473.
- Largest standardized mean differences between fraud and legitimate on day 1: V17 (-8.59), V14 (-7.97), V12 (-6.37), V3 (-6.10), V10 (-5.45), V16 (-5.14), V7 (-4.94), V11 (+3.76).
- Largest correlations with `Class` on day 1: V17 (-0.378), V14 (-0.351), V12 (-0.280), V3 (-0.269).
- Maximum absolute correlation between V features: 0.245.
- PCA (day 1, preprocessed features): 20, 24 and 28 components are needed for 90%, 95% and 99% of the variance. There is little compression, because V1-V28 are already PCA outputs.
- V1-V28 are anonymous. We say that a feature separates the classes, never what it means.

## Limitations
Only 281 frauds on day 1, so fold scores are noisy and folds differ a lot (for example KNN: 0.543 to 0.874). These are quick checks with default settings. Member 2 does the real tuning.
