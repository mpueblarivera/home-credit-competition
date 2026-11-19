# Feature Engineering Summary — Home Credit Default Risk (`fe_domain_v1`)

## 1. Dataset Versioning & SHA-256 Hashes

| Dataset | Path | Shape (Rows x Cols) | SHA-256 Hash |
| :--- | :--- | :--- | :--- |
| Input Raw Train | `data/raw/train.parquet` | `171202x34` | `5ce9ae5a4a41d6f09dc83f4205c0254266fb85a9248b50b46b7a8418c624b1a4` |
| Input Raw Test | `data/raw/test.parquet` | `61500x33` | `0150b8e734598981a584de9b3ac923af12ce5da08133d715ede46cf1bd5bac4e` |
| Processed Train FE | `data/processed/train_fe.parquet` | `171202x171` | `870dfe79047499dc2da3e9b72df7e652645a3aa194dfcca68d654465808d9059` |
| Processed Test FE | `data/processed/test_fe.parquet` | `61500x170` | `f37df595b87c11ca93167286167d8145fb97b32091c7790838a0935b4c52b9fb` |

### Feature Space Expansion
- **Raw Train Shape**: `171,202 x 34`
- **Raw Test Shape**: `61,500 x 33`
- **Processed Train Shape (`train_fe.parquet`)**: `171,202 x 171`
- **Processed Test Shape (`test_fe.parquet`)**: `61,500 x 170`
- **New Engineered Features Created**: `137`
- **Total Predictor Columns (excluding `SK_ID_CURR` & `TARGET`)**: `169`

---

## 2. Feature Catalog by Domain Block

### Block A — Anomaly Cleaning & Temporal Conversions (`9` features)
- **Sentinel Treatment**: `DAYS_EMPLOYED == 365243` flagged in `DAYS_EMPLOYED_ANOM` (`30,898` rows in Train, `10,565` rows in Test) and replaced with `null` along with any `DAYS_* > 0`.
- **Features**: `DAYS_EMPLOYED_ANOM`, `AGE_YEARS`, `EMPLOYED_YEARS`, `REGISTRATION_YEARS`, `ID_PUBLISH_YEARS`, `PHONE_CHANGE_YEARS`, `ROW_MISSING_COUNT`, `EXT_SOURCE_MISSING_COUNT`, `BUREAU_REQ_MISSING_COUNT`

### Block B — Financial Ratios & Credit Affordability (`13` features)
- **Domain Logic**: Debt-to-income (`CREDIT_TO_INCOME_RATIO`), debt-service-to-income (`ANNUITY_TO_INCOME_RATIO`), implied loan term (`CREDIT_TO_ANNUITY_RATIO`), over-financing vs goods value (`CREDIT_TO_GOODS_RATIO`, `GOODS_MINUS_CREDIT`), family per-capita ratios, and `log1p` transforms of skewed monetary amounts (`AMT_INCOME_TOTAL` max `13.5M`).
- **Features**: `CREDIT_TO_INCOME_RATIO`, `ANNUITY_TO_INCOME_RATIO`, `CREDIT_TO_ANNUITY_RATIO`, `CREDIT_TO_GOODS_RATIO`, `GOODS_MINUS_CREDIT`, `ANNUITY_TO_GOODS_RATIO`, `INCOME_PER_FAM_MEMBER`, `CREDIT_PER_FAM_MEMBER`, `INCOME_MINUS_ANNUITY`, `CHILDREN_TO_FAM_RATIO`, `LOG_AMT_INCOME_TOTAL`, `LOG_AMT_CREDIT`, `LOG_AMT_ANNUITY`

### Block C — Temporal Stability, Contact & Bureau Inquiry Ratios (`10` features)
- **Domain Logic**: Career tenure fraction of age (`EMPLOYED_TO_AGE_RATIO`), estimated age at employment start, vehicle age relative to applicant age/tenure, document & registration recency ratios, contact reachability sum, and short-term vs annual credit bureau inquiry intensity.
- **Features**: `EMPLOYED_TO_AGE_RATIO`, `AGE_AT_EMPLOYMENT_START`, `CAR_TO_AGE_RATIO`, `CAR_TO_EMPLOYED_RATIO`, `ID_PUBLISH_TO_AGE_RATIO`, `REGISTRATION_TO_AGE_RATIO`, `PHONE_CHANGE_TO_AGE_RATIO`, `CONTACT_FLAGS_SUM`, `BUREAU_REQ_TOTAL`, `BUREAU_REQ_SHORT_TO_YEAR_RATIO`

### Block D — `EXT_SOURCE` Horizontal Statistics & Non-Linear Interactions (`13` features)
- **Domain Logic**: Horizontal row aggregations (`MEAN`, `MIN`, `MAX`, `RANGE`, sample `STD`), domain-weighted combination (`2*EXT_1 + 3*EXT_2 + 3*EXT_3` with row-mean imputation), pairwise/triple products, and interactions with credit duration (`CREDIT_TO_ANNUITY_RATIO`), age (`AGE_YEARS`), and regional rating (`REGION_RATING_CLIENT`).
- **Features**: `EXT_SOURCE_MEAN`, `EXT_SOURCE_MIN`, `EXT_SOURCE_MAX`, `EXT_SOURCE_RANGE`, `EXT_SOURCE_STD`, `EXT_SOURCE_WEIGHTED`, `EXT_SOURCE_1_x_2`, `EXT_SOURCE_2_x_3`, `EXT_SOURCE_1_x_3`, `EXT_SOURCE_1_x_2_x_3`, `EXT_MEAN_div_CREDIT_ANNUITY`, `EXT_MEAN_x_AGE`, `EXT_MEAN_div_REGION_RATING`

### Block E — Contextual Group Aggregations, Frequency Encoding & OOF Target Encoding (`92` features)
- **Group Aggregations**: Mean and standard deviation of `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `CREDIT_TO_ANNUITY_RATIO`, and `EXT_SOURCE_MEAN` across `['NAME_INCOME_TYPE']`, `['NAME_EDUCATION_TYPE']`, `['OCCUPATION_TYPE']`, and `['CODE_GENDER', 'NAME_EDUCATION_TYPE']`, plus applicant-to-group ratios and differences.
- **Frequency Encoding**: Relative frequency learned on `train_df` for all 8 categorical variables (`*_FREQ`).
- **Out-Of-Fold Target Encoding**: Stratified 5-Fold m-estimate smoothed target encoding (`m = 20.0`) for `ORGANIZATION_TYPE`, `OCCUPATION_TYPE`, `NAME_INCOME_TYPE`, and `NAME_EDUCATION_TYPE`.

---

## 3. Top 25 Features by Univariate ROC-AUC on `train_fe.parquet`

| Rank | Feature | Engineered? | Valid N | Missing % | Raw ROC-AUC | Effective ROC-AUC | Abs Gini | Pearson Corr |
| ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `EXT_SOURCE_1_x_2_x_3` | Yes | 36,164 | 78.88% | 0.2580 | **0.7420** | 0.4839 | -0.1878 |
| 2 | `EXT_SOURCE_1_x_3` | Yes | 36,222 | 78.84% | 0.2751 | **0.7249** | 0.4498 | -0.1875 |
| 3 | `EXT_SOURCE_2_x_3` | Yes | 116,393 | 32.01% | 0.2810 | **0.7190** | 0.4380 | -0.2009 |
| 4 | `EXT_SOURCE_MEAN` | Yes | 171,085 | 0.07% | 0.2940 | **0.7060** | 0.4121 | -0.2110 |
| 5 | `EXT_SOURCE_WEIGHTED` | Yes | 171,085 | 0.07% | 0.2940 | **0.7060** | 0.4119 | -0.2112 |
| 6 | `EXT_SOURCE_MEAN_TO_GRP_INC_TYPE_MEAN_RATIO` | Yes | 171,085 | 0.07% | 0.2981 | **0.7019** | 0.4037 | -0.2070 |
| 7 | `EXT_SOURCE_MEAN_MINUS_GRP_INC_TYPE_MEAN` | Yes | 171,085 | 0.07% | 0.2984 | **0.7016** | 0.4032 | -0.2058 |
| 8 | `EXT_SOURCE_MEAN_MINUS_GRP_EDU_TYPE_MEAN` | Yes | 171,085 | 0.07% | 0.2987 | **0.7013** | 0.4026 | -0.2063 |
| 9 | `EXT_SOURCE_MEAN_TO_GRP_EDU_TYPE_MEAN_RATIO` | Yes | 171,085 | 0.07% | 0.2987 | **0.7013** | 0.4026 | -0.2067 |
| 10 | `EXT_SOURCE_MEAN_TO_GRP_OCC_TYPE_MEAN_RATIO` | Yes | 171,085 | 0.07% | 0.3009 | **0.6991** | 0.3982 | -0.2044 |
| 11 | `EXT_SOURCE_MEAN_MINUS_GRP_OCC_TYPE_MEAN` | Yes | 171,085 | 0.07% | 0.3011 | **0.6989** | 0.3978 | -0.2032 |
| 12 | `EXT_SOURCE_1_x_2` | Yes | 52,187 | 69.52% | 0.3011 | **0.6989** | 0.3978 | -0.1759 |
| 13 | `EXT_SOURCE_MEAN_MINUS_GRP_GEN_EDU_MEAN` | Yes | 171,085 | 0.07% | 0.3018 | **0.6982** | 0.3965 | -0.2030 |
| 14 | `EXT_SOURCE_MEAN_TO_GRP_GEN_EDU_MEAN_RATIO` | Yes | 171,085 | 0.07% | 0.3018 | **0.6982** | 0.3964 | -0.2038 |
| 15 | `EXT_MEAN_x_AGE` | Yes | 171,085 | 0.07% | 0.3081 | **0.6919** | 0.3839 | -0.1803 |
| 16 | `EXT_MEAN_div_REGION_RATING` | Yes | 171,085 | 0.07% | 0.3095 | **0.6905** | 0.3810 | -0.1525 |
| 17 | `EXT_SOURCE_MIN` | Yes | 171,085 | 0.07% | 0.3164 | **0.6836** | 0.3672 | -0.1804 |
| 18 | `EXT_SOURCE_MAX` | Yes | 171,085 | 0.07% | 0.3195 | **0.6805** | 0.3609 | -0.1880 |
| 19 | `EXT_SOURCE_3` | No (Raw) | 116,616 | 31.88% | 0.3204 | **0.6796** | 0.3591 | -0.1783 |
| 20 | `EXT_SOURCE_1` | No (Raw) | 52,274 | 69.47% | 0.3353 | **0.6647** | 0.3294 | -0.1540 |
| 21 | `EXT_SOURCE_2` | No (Raw) | 170,833 | 0.22% | 0.3418 | **0.6582** | 0.3164 | -0.1626 |
| 22 | `EXT_MEAN_div_CREDIT_ANNUITY` | Yes | 171,085 | 0.07% | 0.3634 | **0.6366** | 0.2732 | -0.1209 |
| 23 | `CAR_TO_EMPLOYED_RATIO` | Yes | 52,580 | 69.29% | 0.5879 | **0.5879** | 0.1758 | +0.0326 |
| 24 | `DAYS_BIRTH` | No (Raw) | 171,202 | 0.00% | 0.5844 | **0.5844** | 0.1688 | +0.0795 |
| 25 | `AGE_YEARS` | Yes | 171,202 | 0.00% | 0.4156 | **0.5844** | 0.1688 | -0.0795 |

---

## 4. Anti-Leakage & Data Integrity Guarantees

1. **Strict Train-Only Fitting for Group & Frequency Statistics**: All group means/standard deviations (`GRP_*`) and categorical frequency tables (`*_FREQ`) are computed exclusively on `train_df` and left-joined onto `train_df` and `test_df`. Unseen categories in `test_df` fall back cleanly to `0.0` (for frequencies) or `null`/global prior without inspecting test distributions.
2. **Out-Of-Fold (OOF) Target Encoding with m-Estimate Smoothing**: Target encoding (`*_OOF_TE`) on `train_df` uses deterministic 5-fold `StratifiedKFold` (`get_cv_splits` from `src.validation`, `random_state=42`). Each validation fold receives target encoding statistics computed strictly from its corresponding 4 training folds with smoothing parameter `m = 20.0`, eliminating in-fold target leakage.
3. **Sentinel & Infinity Sanitization**: `DAYS_EMPLOYED == 365243` and any positive values in `DAYS_*` are converted to `null` prior to ratio construction. All floating-point columns (`Float32`, `Float64`) are scanned for `±inf` via `.is_infinite()` and replaced with `null`.
4. **Exact Schema & Column Alignment**: `train_fe.parquet` (`171,202 x 171`) and `test_fe.parquet` (`61,500 x 170`) share the exact same feature order and Polars data types, differing solely by the presence of `TARGET` in `train_fe.parquet`.
