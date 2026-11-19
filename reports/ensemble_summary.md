# Ensemble & Multi-Family Diversity Summary (ML-02 Phase 5)

- **Run Name**: `ensemble_v2`
- **Champion**: `Official 3-GBDT Ensemble (weighted_rank_avg)`
- **Final OOF ROC-AUC**: `0.762740`
- **ML-01 Baseline OOF ROC-AUC**: `0.758333`
- **Lift vs ML-01 Baseline**: `+0.004407`

## 1. Individual Model Family OOF ROC-AUC

| Model Family | OOF ROC-AUC |
| :--- | ---: |
| LightGBM (Optuna v2) | 0.760672 |
| CatBoost (Optuna v2) | 0.761339 |
| XGBoost (Optuna v2) | 0.761861 |
| Linear (LogisticRegression C=0.1) | 0.752030 |

## 2. Official 3-GBDT Ensemble Strategies (Out-Of-Fold)

| Strategy | OOF ROC-AUC |
| :--- | ---: |
| Weighted Probability Blend | 0.762676 |
| Weighted Rank Averaging | 0.762740 |
| Logistic Regression Stacking (Logits) | 0.762623 |

**Best 3-GBDT Strategy**: `weighted_rank_avg` (`0.762740`)

## 3. Linear Diversity Experiment (4-Model Stacking)

- **4-Model Stacking OOF ROC-AUC**: `0.762617`
- **Required Margin**: `+0.000050` over 3-GBDT Ensemble
- **Promoted to Official Champion?**: `False`
- **Status**: 4-model stacking (0.762617) did not exceed 3-GBDT ensemble (0.762740) by > 0.000050; linear experiment documented as non-official (discarded).

## 4. Submission Validation (`output/submission.csv`)

- **Rows × Cols**: `61500 × 2`
- **Nulls / NaNs**: `0 / 0`
- **Probability Range**: `[0.000039, 0.999970]`
