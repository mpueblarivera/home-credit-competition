# Ensemble v3 Summary: Expert Meta-Stacking & Isolated MLP Gate (ML-03 Phase 5)

- **Run Name**: `ensemble_v3`
- **Champion**: `M1 Expert Meta-Ensemble (logit_stacking)` (`M1`)
- **Final OOF ROC-AUC**: `0.763894`
- **ML-02 Benchmark (`M0`)**: `0.762740` (ref: `0.762740`)
- **Lift vs ML-02 Benchmark**: `+0.001154`
- **Submission Updated (`output/submission.csv`)**: `True`

## 1. Individual Model & Expert OOF ROC-AUC

| Model / Expert | OOF ROC-AUC |
| :--- | ---: |
| LightGBM (Optuna v2) | 0.760672 |
| CatBoost (Optuna v2) | 0.761339 |
| XGBoost (Optuna v2) | 0.761861 |
| No-EXT Expert (v3) | 0.715761 |
| Regime Expert: Employed Anom (v3) | 0.760217 |
| Regime Expert: Bureau Missing (v3) | 0.758726 |
| MLPClassifier Isolated (v3) | 0.742802 |

## 2. Progressive Evaluation (M0 vs M1 vs M2, 5-Fold OOF)

| Stage / Strategy | OOF ROC-AUC | Delta vs M0 |
| :--- | ---: | ---: |
| **M0**: 3-GBDT Weighted Rank Avg | 0.762740 | +0.000000 |
| **M1**: Weighted Rank Avg (6 signals) | 0.763704 | +0.000964 |
| **M1**: Logit Stacking (6 signals) | 0.763894 | +0.001154 |
| **M1**: Conditional Regime Blending (6 signals) | 0.763705 | +0.000964 |
| **M1 Winner** (`logit_stacking`) | **0.763894** | **+0.001154** |
| **M2**: M1 Winner + Isolated MLP (`logit_stacking`) | 0.763886 | +0.001145 |

## 3. Isolated MLP Gate Decision

- **M1 Base Experts OOF AUC**: `0.763894`
- **M2 (+ MLP) OOF AUC**: `0.763886`
- **Required Margin**: `+0.000050`
- **MLP Promoted?**: `False` (`discarded_non_official`)
- **Reason**: M2 (+MLP) OOF AUC (0.763886) did not exceed M1 (0.763894) by > 0.000050; MLP discarded as non-official experiment.

## 4. Regime Slice Comparison (OOF ROC-AUC)

| Slice | M0 | M1 | M2 |
| :--- | ---: | ---: | ---: |
| `global` | 0.762740 | 0.763894 | 0.763886 |
| `days_employed_anom_1` | 0.733467 | 0.736174 | 0.736192 |
| `days_employed_anom_0` | 0.762990 | 0.764008 | 0.763999 |
| `ext_missing_ge_2` | 0.739879 | 0.741656 | 0.741697 |
| `ext_missing_lt_2` | 0.768877 | 0.769863 | 0.769842 |

## 5. Submission Status

- **Submission Updated**: `True`
- **Rows × Cols**: `61500 × 2`
- **Nulls / NaNs**: `0 / 0`
