# Ensemble v3 Summary: Expert Meta-Stacking & Isolated MLP Gate

- **Run Name**: `ensemble_v3_final`
- **Use v3 GBDTs**: `True`
- **Champion**: `M1 Expert Meta-Ensemble (logit_stacking)` (`M1`)
- **Final OOF ROC-AUC**: `0.765593`
- **ML-02 Benchmark (`M0`)**: `0.765243` (ref: `0.762740`)
- **Lift vs ML-02 Benchmark**: `+0.002853`
- **ML-03 Benchmark**: `0.763894`
- **Lift vs ML-03 Benchmark**: `+0.001699`
- **Submission Updated (`output/submission.csv`)**: `True`

## 1. Individual Model & Expert OOF ROC-AUC

| Model / Expert | OOF ROC-AUC |
| :--- | ---: |
| LightGBM (v3) | 0.762473 |
| CatBoost (v3) | 0.764089 |
| XGBoost (v3) | 0.763932 |
| No-EXT Expert (v3) | 0.715761 |
| Regime Expert: Employed Anom (v3) | 0.760217 |
| Regime Expert: Bureau Missing (v3) | 0.758726 |
| MLPClassifier Isolated (v3) | 0.742802 |

## 2. Progressive Evaluation (M0 vs M1 vs M2, 5-Fold OOF)

| Stage / Strategy | OOF ROC-AUC | Delta vs M0 |
| :--- | ---: | ---: |
| **M0**: 3-GBDT Weighted Rank Avg | 0.765243 | +0.000000 |
| **M1**: Weighted Rank Avg (6 signals) | 0.765514 | +0.000272 |
| **M1**: Logit Stacking (6 signals) | 0.765593 | +0.000350 |
| **M1**: Conditional Regime Blending (6 signals) | 0.765247 | +0.000004 |
| **M1 Winner** (`logit_stacking`) | **0.765593** | **+0.000350** |
| **M2**: M1 Winner + Isolated MLP (`logit_stacking`) | 0.765582 | +0.000339 |

## 3. Isolated MLP Gate Decision

- **M1 Base Experts OOF AUC**: `0.765593`
- **M2 (+ MLP) OOF AUC**: `0.765582`
- **Required Margin**: `+0.000050`
- **MLP Promoted?**: `False` (`discarded_non_official`)
- **Reason**: M2 (+MLP) OOF AUC (0.765582) did not exceed M1 (0.765593) by > 0.000050; MLP discarded as non-official experiment.

## 4. Regime Slice Comparison (OOF ROC-AUC)

| Slice | M0 | M1 | M2 |
| :--- | ---: | ---: | ---: |
| `global` | 0.765243 | 0.765593 | 0.765582 |
| `days_employed_anom_1` | 0.738276 | 0.739143 | 0.739137 |
| `days_employed_anom_0` | 0.765229 | 0.765543 | 0.765532 |
| `ext_missing_ge_2` | 0.743361 | 0.744024 | 0.744005 |
| `ext_missing_lt_2` | 0.771119 | 0.771400 | 0.771391 |

## 5. Submission Status

- **Submission Updated**: `True`
- **Rows × Cols**: `61500 × 2`
- **Nulls / NaNs**: `0 / 0`
