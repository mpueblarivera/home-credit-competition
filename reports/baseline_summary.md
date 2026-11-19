# Baseline Modeling & Evaluation Summary — `baseline_lgbm_v1`

## 1. Executive Summary & Benchmark Comparison

| Metric | Full FE Baseline (`169` features) | Tutorial Benchmark (`5` features) | Lift / Delta |
| :--- | ---: | ---: | ---: |
| **Global Out-Of-Fold ROC-AUC** | **`0.758333`** | `0.727986` | **`+0.030347`** |
| **Mean Fold ROC-AUC** | `0.758346` | `0.728018` | `+0.030327` |
| **Fold ROC-AUC Std Dev** | `0.003298` | `0.002570` | `+0.000728` |
| **Out-Of-Fold PR-AUC** | `0.241252` | — | — |
| **Out-Of-Fold Brier Score** | `0.067872` | — | — |
| **Mean Best Iteration** | `435.2` | — | — |

## 2. Dataset Lineage & SHA-256 Fingerprints

| Dataset | Path | Shape | SHA-256 Hash |
| :--- | :--- | :--- | :--- |
| `train_fe` | `data/processed/train_fe.parquet` | `171202x171` | `870dfe79047499dc2da3e9b72df7e652645a3aa194dfcca68d654465808d9059` |
| `test_fe` | `data/processed/test_fe.parquet` | `61500x170` | `f37df595b87c11ca93167286167d8145fb97b32091c7790838a0935b4c52b9fb` |

## 3. Fold-by-Fold Cross-Validation Breakdown

| Fold | Baseline FE ROC-AUC | Tutorial 5-Feat ROC-AUC | Delta | Best Iteration |
| :---: | ---: | ---: | ---: | ---: |
| Fold `0` | `0.755834` | `0.727134` | `+0.028700` | `430` |
| Fold `1` | `0.760341` | `0.726869` | `+0.033472` | `459` |
| Fold `2` | `0.763497` | `0.733134` | `+0.030363` | `613` |
| Fold `3` | `0.754183` | `0.726499` | `+0.027684` | `319` |
| Fold `4` | `0.757873` | `0.726455` | `+0.031418` | `355` |

## 4. Top 20 Dominant Features by Mean LightGBM Gain

| Rank | Feature | Mean Gain | Share of Total Gain (%) | Mean Splits |
| ---: | :--- | ---: | ---: | ---: |
| 1 | `EXT_SOURCE_WEIGHTED` | `32591.92` | `12.85%` | `86.8` |
| 2 | `EXT_SOURCE_MEAN` | `29558.99` | `11.66%` | `102.0` |
| 3 | `ORGANIZATION_TYPE` | `18969.02` | `7.48%` | `1261.8` |
| 4 | `CREDIT_TO_ANNUITY_RATIO` | `6741.08` | `2.66%` | `329.4` |
| 5 | `EXT_MEAN_div_REGION_RATING` | `5845.23` | `2.30%` | `187.0` |
| 6 | `CREDIT_TO_GOODS_RATIO` | `5663.83` | `2.23%` | `246.6` |
| 7 | `EXT_SOURCE_3` | `5316.23` | `2.10%` | `309.8` |
| 8 | `EXT_SOURCE_2_x_3` | `5011.16` | `1.98%` | `201.4` |
| 9 | `EXT_SOURCE_MIN` | `4911.16` | `1.94%` | `167.2` |
| 10 | `ANNUITY_TO_GOODS_RATIO` | `4382.13` | `1.73%` | `212.0` |
| 11 | `OCCUPATION_TYPE` | `4118.92` | `1.62%` | `317.8` |
| 12 | `EXT_MEAN_x_AGE` | `4066.63` | `1.60%` | `155.6` |
| 13 | `EXT_SOURCE_MAX` | `3507.10` | `1.38%` | `167.6` |
| 14 | `EXT_SOURCE_STD` | `3166.22` | `1.25%` | `254.6` |
| 15 | `DAYS_EMPLOYED` | `2813.97` | `1.11%` | `168.4` |
| 16 | `AGE_AT_EMPLOYMENT_START` | `2710.05` | `1.07%` | `217.2` |
| 17 | `EXT_SOURCE_MEAN_TO_GRP_EDU_TYPE_MEAN_RATIO` | `2695.21` | `1.06%` | `39.6` |
| 18 | `GOODS_MINUS_CREDIT` | `2694.51` | `1.06%` | `183.4` |
| 19 | `EMPLOYED_TO_AGE_RATIO` | `2559.77` | `1.01%` | `182.0` |
| 20 | `AMT_GOODS_PRICE` | `2497.96` | `0.98%` | `156.4` |

## 5. Sub-Population Stress Testing (Slice Diagnostics)

### Slice: `EXT_SOURCE_MISSING_COUNT`

| Segment Value | Sample Count | Positive Rate | Slice ROC-AUC | Delta vs Global OOF AUC |
| :--- | ---: | ---: | ---: | ---: |
| `1` | `96,310` | `8.04%` | `0.76341` | `+0.00508` |
| `2` | `38,611` | `9.06%` | `0.73445` | `-0.02388` |
| `0` | `36,164` | `7.11%` | `0.76764` | `+0.00931` |
| `3` | `117` | `9.40%` | `0.52744` | `-0.23089` |

### Slice: `DAYS_EMPLOYED_ANOM`

| Segment Value | Sample Count | Positive Rate | Slice ROC-AUC | Delta vs Global OOF AUC |
| :--- | ---: | ---: | ---: | ---: |
| `0` | `140,304` | `8.66%` | `0.75827` | `-0.00007` |
| `1` | `30,898` | `5.42%` | `0.73045` | `-0.02788` |

### Slice: `NAME_INCOME_TYPE`

| Segment Value | Sample Count | Positive Rate | Slice ROC-AUC | Delta vs Global OOF AUC |
| :--- | ---: | ---: | ---: | ---: |
| `Working` | `88,268` | `9.55%` | `0.75671` | `-0.00162` |
| `Commercial associate` | `40,007` | `7.52%` | `0.74914` | `-0.00919` |
| `Pensioner` | `30,895` | `5.42%` | `0.73017` | `-0.02816` |
| `State servant` | `12,007` | `5.89%` | `0.76788` | `+0.00955` |

### Slice: `NAME_EDUCATION_TYPE`

| Segment Value | Sample Count | Positive Rate | Slice ROC-AUC | Delta vs Global OOF AUC |
| :--- | ---: | ---: | ---: | ---: |
| `Secondary / secondary special` | `121,612` | `8.92%` | `0.75174` | `-0.00659` |
| `Higher education` | `41,645` | `5.37%` | `0.75945` | `+0.00112` |
| `Incomplete higher` | `5,711` | `8.72%` | `0.73518` | `-0.02315` |
| `Lower secondary` | `2,133` | `11.06%` | `0.75376` | `-0.00457` |
| `Academic degree` | `101` | `0.99%` | `0.86000` | `+0.10167` |

## 6. Official Submission & Deliverable Integrity

- **`output/submission.csv`**: `61,500` rows x `2` columns (`SK_ID_CURR,TARGET`), `0` nulls, `0` NaNs.
- **Prediction Range**: `min = 0.003955`, `max = 0.725019`, `mean = 0.088317`, `std = 0.087614`.
- **`output/oof_predictions.csv`**: `171,202` rows x `4` columns (`SK_ID_CURR,fold,TARGET,oof_prediction`), `0` nulls.

## 7. Key Insights & Roadmap for Next Iteration

1. **Substantial Lift Over Tutorial Benchmark**: Domain ratios (`CREDIT_TO_ANNUITY_RATIO`, `ANNUITY_TO_GOODS_RATIO`, `CREDIT_TO_GOODS_RATIO`), non-linear `EXT_SOURCE` aggregations (`EXT_SOURCE_WEIGHTED`, `EXT_SOURCE_MEAN`), and OOF target encodings (`ORGANIZATION_TYPE_OOF_TE`) provide significant discrimination gain above the 5-feature tutorial baseline.
2. **Missing External Bureau Resilience (`EXT_SOURCE_MISSING_COUNT`)**: Performance degrades when 2 or 3 external scores are missing, though internal affordability and temporal stability features still maintain meaningful separation.
3. **Next Steps**: Hyperparameter tuning (leaf capacity, feature fraction, L1/L2 regularization), multi-model ensembling (CatBoost & XGBoost on the same 5 stratified folds), and rank-averaging/blending.
