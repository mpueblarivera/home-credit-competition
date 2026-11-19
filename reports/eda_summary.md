# Exploratory Data Analysis (EDA) Summary — Home Credit Default Risk

## 1. Dataset Versioning & Target Class Balance

| Dataset | Path | Shape (Rows x Cols) | SHA-256 Hash |
| :--- | :--- | :--- | :--- |
| Raw Train Parquet | `data/raw/train.parquet` | `171202x34` | `5ce9ae5a4a41d6f09dc83f4205c0254266fb85a9248b50b46b7a8418c624b1a4` |
| Raw Test Parquet | `data/raw/test.parquet` | `61500x33` | `0150b8e734598981a584de9b3ac923af12ce5da08133d715ede46cf1bd5bac4e` |
| Input Train CSV | `input/train.csv` | `171202x34` | `b8dd5a61771d8eb2821972c1b7d3f2f747cc66471f4d34153036d2d9c458ecf1` |
| Input Test CSV | `input/test.csv` | `61500x33` | `dfb7aeb96e5af3d8616acaaba6b23cec8680845cfd525f7c08de15c6d2d42c65` |

### Target Class Distribution (`train.parquet`)
- **Total Rows**: `171,202`
- **Positive Class (`TARGET == 1`, Default)**: `13,821` (`8.0729%`)
- **Negative Class (`TARGET == 0`, Non-Default)**: `157,381` (`91.9271%`)
- **Imbalance Ratio (Neg / Pos)**: `11.39 : 1`

---

## 2. Missing Values Audit (Train vs Test)

| Feature | Dtype | Train Null Count | Train Null % | Test Null Count | Test Null % | Abs Diff % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `EXT_SOURCE_1` | `Float64` | 118,928 | 69.47% | 42,912 | 69.78% | 0.31% |
| `OWN_CAR_AGE` | `Float64` | 112,992 | 66.00% | 40,909 | 66.52% | 0.52% |
| `EXT_SOURCE_3` | `Float64` | 54,586 | 31.88% | 19,690 | 32.02% | 0.13% |
| `AMT_REQ_CREDIT_BUREAU_HOUR` | `Float64` | 23,116 | 13.50% | 8,513 | 13.84% | 0.34% |
| `AMT_REQ_CREDIT_BUREAU_MON` | `Float64` | 23,116 | 13.50% | 8,513 | 13.84% | 0.34% |
| `AMT_REQ_CREDIT_BUREAU_QRT` | `Float64` | 23,116 | 13.50% | 8,513 | 13.84% | 0.34% |
| `AMT_REQ_CREDIT_BUREAU_YEAR` | `Float64` | 23,116 | 13.50% | 8,513 | 13.84% | 0.34% |
| `EXT_SOURCE_2` | `Float64` | 369 | 0.22% | 130 | 0.21% | 0.00% |
| `CNT_FAM_MEMBERS` | `Float64` | 2 | 0.00% | 0 | 0.00% | 0.00% |
| `SK_ID_CURR` | `Int64` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `NAME_CONTRACT_TYPE` | `String` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `CODE_GENDER` | `String` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `CNT_CHILDREN` | `Int64` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `AMT_INCOME_TOTAL` | `Float64` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `AMT_CREDIT` | `Float64` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `AMT_ANNUITY` | `Float64` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `AMT_GOODS_PRICE` | `Float64` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `NAME_INCOME_TYPE` | `String` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `NAME_EDUCATION_TYPE` | `String` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `NAME_FAMILY_STATUS` | `String` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `NAME_HOUSING_TYPE` | `String` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `REGION_POPULATION_RELATIVE` | `Float64` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `DAYS_BIRTH` | `Int64` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `DAYS_EMPLOYED` | `Int64` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `DAYS_REGISTRATION` | `Float64` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `DAYS_ID_PUBLISH` | `Int64` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `FLAG_MOBIL` | `Int64` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `FLAG_EMP_PHONE` | `Int64` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `FLAG_WORK_PHONE` | `Int64` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `OCCUPATION_TYPE` | `String` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `REGION_RATING_CLIENT` | `Int64` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `ORGANIZATION_TYPE` | `String` | 0 | 0.00% | 0 | 0.00% | 0.00% |
| `DAYS_LAST_PHONE_CHANGE` | `Float64` | 0 | 0.00% | 0 | 0.00% | 0.00% |

---

## 3. Anomaly & Outlier Audit

### 3.1 `DAYS_EMPLOYED == 365243` Sentinel Anomaly
- In both Train and Test sets, `DAYS_EMPLOYED = 365243` (+1,000 years in the future) acts as a sentinel code for pensioners/unemployed applicants.
- **Train Anomalous Rows (`DAYS_EMPLOYED == 365243`)**: `30,898` (`18.05%`)
- **Test Anomalous Rows (`DAYS_EMPLOYED == 365243`)**: `10,565` (`17.18%`)
- **Default Rate (`TARGET == 1`) in Anomalous Group**: `5.42%`
- **Default Rate (`TARGET == 1`) in Regular Employment Group**: `8.66%`

### 3.2 Quantitative Distribution Audit (Min, P01, Median, Mean, P99, Max)

| Feature | Valid N | Null % | Min | P01 | Median | Mean | P99 | Max | Count > 0 | Count == 0 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DAYS_BIRTH` | 171,202 | 0.00% | -25229.00 | -24404.00 | -15778.00 | -16045.34 | -8256.00 | -7673.00 | 0 | 0 |
| `DAYS_REGISTRATION` | 171,202 | 0.00% | -24672.00 | -13894.00 | -4515.00 | -4994.98 | -50.00 | 0.00 | 0 | 38 |
| `DAYS_ID_PUBLISH` | 171,202 | 0.00% | -7197.00 | -5441.00 | -3247.00 | -2990.49 | -60.00 | 0.00 | 0 | 6 |
| `DAYS_LAST_PHONE_CHANGE` | 171,202 | 0.00% | -4173.00 | -3157.00 | -757.00 | -962.41 | 0.00 | 0.00 | 0 | 20,971 |
| `AMT_INCOME_TOTAL` | 171,202 | 0.00% | 26100.00 | 45000.00 | 146250.00 | 168371.21 | 463500.00 | 13500000.00 | 171,202 | 0 |
| `AMT_CREDIT` | 171,202 | 0.00% | 45000.00 | 76410.00 | 514602.00 | 599129.31 | 1868814.00 | 4050000.00 | 171,202 | 0 |
| `AMT_ANNUITY` | 171,202 | 0.00% | 1980.00 | 6187.50 | 24916.50 | 27120.07 | 70132.50 | 170986.50 | 171,202 | 0 |
| `AMT_GOODS_PRICE` | 171,202 | 0.00% | 45000.00 | 67500.00 | 450000.00 | 538056.90 | 1800000.00 | 2254500.00 | 171,202 | 0 |
| `CNT_CHILDREN` | 171,202 | 0.00% | 0.00 | 0.00 | 0.00 | 0.42 | 3.00 | 14.00 | 51,252 | 119,950 |
| `CNT_FAM_MEMBERS` | 171,200 | 0.00% | 1.00 | 1.00 | 2.00 | 2.15 | 5.00 | 16.00 | 171,200 | 0 |
| `OWN_CAR_AGE` | 58,210 | 66.00% | 0.00 | 0.00 | 9.00 | 12.02 | 64.00 | 91.00 | 57,027 | 1,183 |

**Key Quantitative Anomaly Findings:**
- `AMT_INCOME_TOTAL` exhibits an extreme right-tail outlier of `13,500,000.0` (vs P99 of `463,500.0` and median `146,250.0`), motivating log-transform (`log1p`) and winsorization/clipping of income ratios.
- `CNT_CHILDREN` reaches up to `14` children (and `CNT_FAM_MEMBERS` up to `16`), whereas 99% of applicants have `<= 3` children.
- `DAYS_LAST_PHONE_CHANGE` is `<= 0` for all valid rows (`0` values in `20,971` rows indicate phone change on the day of application or no change recorded).
- `OWN_CAR_AGE` has values up to `91` years (P99 is `64.0`), with `66.00%` missing values corresponding primarily to applicants who do not own a car.

### 3.3 Rare & Anomalous Categorical Values (<1% in Train)

| Column | Category | Train Count | Train % | Test Count | Test % | Target Pos | Target Rate % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CODE_GENDER` | `XNA` | 4 | 0.0023% | 0 | 0.0000% | 0 | 0.00% |
| `NAME_EDUCATION_TYPE` | `Academic degree` | 101 | 0.0590% | 24 | 0.0390% | 1 | 0.99% |
| `NAME_FAMILY_STATUS` | `Unknown` | 2 | 0.0012% | 0 | 0.0000% | 0 | 0.00% |
| `NAME_HOUSING_TYPE` | `Co-op apartment` | 620 | 0.3621% | 237 | 0.3854% | 53 | 8.55% |
| `NAME_HOUSING_TYPE` | `Office apartment` | 1,444 | 0.8434% | 522 | 0.8488% | 94 | 6.51% |
| `NAME_INCOME_TYPE` | `Maternity leave` | 3 | 0.0018% | 1 | 0.0016% | 1 | 33.33% |
| `NAME_INCOME_TYPE` | `Businessman` | 3 | 0.0018% | 1 | 0.0016% | 0 | 0.00% |
| `NAME_INCOME_TYPE` | `Student` | 9 | 0.0053% | 4 | 0.0065% | 0 | 0.00% |
| `NAME_INCOME_TYPE` | `Unemployed` | 10 | 0.0058% | 6 | 0.0098% | 2 | 20.00% |
| `OCCUPATION_TYPE` | `IT staff` | 306 | 0.1787% | 107 | 0.1740% | 22 | 7.19% |
| `OCCUPATION_TYPE` | `HR staff` | 309 | 0.1805% | 110 | 0.1789% | 22 | 7.12% |
| `OCCUPATION_TYPE` | `Realty agents` | 416 | 0.2430% | 147 | 0.2390% | 31 | 7.45% |
| `OCCUPATION_TYPE` | `Waiters/barmen staff` | 747 | 0.4363% | 287 | 0.4667% | 96 | 12.85% |
| `OCCUPATION_TYPE` | `Secretaries` | 762 | 0.4451% | 204 | 0.3317% | 63 | 8.27% |
| `OCCUPATION_TYPE` | `Low-skill Laborers` | 1,158 | 0.6764% | 468 | 0.7610% | 188 | 16.23% |
| `OCCUPATION_TYPE` | `Private service staff` | 1,457 | 0.8510% | 542 | 0.8813% | 100 | 6.86% |
| `ORGANIZATION_TYPE` | `Industry: type 8` | 8 | 0.0047% | 8 | 0.0130% | 1 | 12.50% |
| `ORGANIZATION_TYPE` | `Trade: type 5` | 26 | 0.0152% | 9 | 0.0146% | 2 | 7.69% |
| `ORGANIZATION_TYPE` | `Trade: type 4` | 37 | 0.0216% | 13 | 0.0211% | 1 | 2.70% |
| `ORGANIZATION_TYPE` | `Industry: type 13` | 37 | 0.0216% | 14 | 0.0228% | 3 | 8.11% |
| `ORGANIZATION_TYPE` | `Religion` | 53 | 0.0310% | 12 | 0.0195% | 4 | 7.55% |
| `ORGANIZATION_TYPE` | `Industry: type 6` | 60 | 0.0350% | 21 | 0.0341% | 5 | 8.33% |
| `ORGANIZATION_TYPE` | `Industry: type 10` | 63 | 0.0368% | 20 | 0.0325% | 4 | 6.35% |
| `ORGANIZATION_TYPE` | `Transport: type 1` | 100 | 0.0584% | 40 | 0.0650% | 5 | 5.00% |
| `ORGANIZATION_TYPE` | `Cleaning` | 146 | 0.0853% | 53 | 0.0862% | 16 | 10.96% |
| `ORGANIZATION_TYPE` | `Mobile` | 175 | 0.1022% | 68 | 0.1106% | 15 | 8.57% |
| `ORGANIZATION_TYPE` | `Legal Services` | 183 | 0.1069% | 49 | 0.0797% | 14 | 7.65% |
| `ORGANIZATION_TYPE` | `Trade: type 1` | 187 | 0.1092% | 65 | 0.1057% | 14 | 7.49% |
| `ORGANIZATION_TYPE` | `Culture` | 203 | 0.1186% | 77 | 0.1252% | 13 | 6.40% |
| `ORGANIZATION_TYPE` | `Industry: type 12` | 215 | 0.1256% | 64 | 0.1041% | 4 | 1.86% |
| `ORGANIZATION_TYPE` | `Realtor` | 242 | 0.1414% | 67 | 0.1089% | 30 | 12.40% |
| `ORGANIZATION_TYPE` | `Advertising` | 243 | 0.1419% | 91 | 0.1480% | 18 | 7.41% |
| `ORGANIZATION_TYPE` | `Industry: type 2` | 262 | 0.1530% | 75 | 0.1220% | 14 | 5.34% |
| `ORGANIZATION_TYPE` | `Emergency` | 303 | 0.1770% | 113 | 0.1837% | 22 | 7.26% |
| `ORGANIZATION_TYPE` | `Telecom` | 310 | 0.1811% | 117 | 0.1902% | 25 | 8.06% |
| `ORGANIZATION_TYPE` | `Insurance` | 316 | 0.1846% | 124 | 0.2016% | 20 | 6.33% |
| `ORGANIZATION_TYPE` | `Industry: type 5` | 328 | 0.1916% | 123 | 0.2000% | 25 | 7.62% |
| `ORGANIZATION_TYPE` | `Trade: type 6` | 354 | 0.2068% | 111 | 0.1805% | 19 | 5.37% |
| `ORGANIZATION_TYPE` | `Industry: type 4` | 442 | 0.2582% | 203 | 0.3301% | 34 | 7.69% |
| `ORGANIZATION_TYPE` | `Electricity` | 539 | 0.3148% | 177 | 0.2878% | 32 | 5.94% |
| `ORGANIZATION_TYPE` | `Hotel` | 545 | 0.3183% | 190 | 0.3089% | 38 | 6.97% |
| `ORGANIZATION_TYPE` | `Industry: type 1` | 593 | 0.3464% | 206 | 0.3350% | 57 | 9.61% |
| `ORGANIZATION_TYPE` | `Transport: type 3` | 662 | 0.3867% | 269 | 0.4374% | 107 | 16.16% |
| `ORGANIZATION_TYPE` | `Industry: type 7` | 777 | 0.4538% | 266 | 0.4325% | 51 | 6.56% |
| `ORGANIZATION_TYPE` | `University` | 779 | 0.4550% | 221 | 0.3593% | 38 | 4.88% |
| `ORGANIZATION_TYPE` | `Services` | 872 | 0.5093% | 314 | 0.5106% | 57 | 6.54% |
| `ORGANIZATION_TYPE` | `Restaurant` | 1,018 | 0.5946% | 369 | 0.6000% | 120 | 11.79% |
| `ORGANIZATION_TYPE` | `Trade: type 2` | 1,035 | 0.6045% | 403 | 0.6553% | 72 | 6.96% |
| `ORGANIZATION_TYPE` | `Security Ministries` | 1,105 | 0.6454% | 367 | 0.5967% | 63 | 5.70% |
| `ORGANIZATION_TYPE` | `Postal` | 1,185 | 0.6922% | 425 | 0.6911% | 98 | 8.27% |
| `ORGANIZATION_TYPE` | `Transport: type 2` | 1,212 | 0.7079% | 465 | 0.7561% | 92 | 7.59% |
| `ORGANIZATION_TYPE` | `Police` | 1,279 | 0.7471% | 445 | 0.7236% | 62 | 4.85% |
| `ORGANIZATION_TYPE` | `Agriculture` | 1,338 | 0.7815% | 522 | 0.8488% | 137 | 10.24% |
| `ORGANIZATION_TYPE` | `Bank` | 1,385 | 0.8090% | 478 | 0.7772% | 69 | 4.98% |
| `ORGANIZATION_TYPE` | `Military` | 1,452 | 0.8481% | 485 | 0.7886% | 72 | 4.96% |
| `ORGANIZATION_TYPE` | `Industry: type 11` | 1,505 | 0.8791% | 543 | 0.8829% | 131 | 8.70% |
| `ORGANIZATION_TYPE` | `Housing` | 1,613 | 0.9422% | 621 | 1.0098% | 136 | 8.43% |

### 3.4 Major Categorical Distributions (>=1% in Train)

| Column | Category | Train Count | Train % | Test Count | Test % | Target Rate % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `CODE_GENDER` | `F` | 112,549 | 65.74% | 39,916 | 64.90% | 7.00% |
| `CODE_GENDER` | `M` | 58,649 | 34.26% | 21,584 | 35.10% | 10.13% |
| `NAME_CONTRACT_TYPE` | `Cash loans` | 154,988 | 90.53% | 55,794 | 90.72% | 8.34% |
| `NAME_CONTRACT_TYPE` | `Revolving loans` | 16,214 | 9.47% | 5,706 | 9.28% | 5.55% |
| `NAME_EDUCATION_TYPE` | `Secondary / secondary special` | 121,612 | 71.03% | 44,154 | 71.80% | 8.92% |
| `NAME_EDUCATION_TYPE` | `Higher education` | 41,645 | 24.33% | 14,474 | 23.53% | 5.37% |
| `NAME_EDUCATION_TYPE` | `Incomplete higher` | 5,711 | 3.34% | 2,087 | 3.39% | 8.72% |
| `NAME_EDUCATION_TYPE` | `Lower secondary` | 2,133 | 1.25% | 761 | 1.24% | 11.06% |
| `NAME_FAMILY_STATUS` | `Married` | 109,323 | 63.86% | 38,946 | 63.33% | 7.56% |
| `NAME_FAMILY_STATUS` | `Single / not married` | 25,285 | 14.77% | 9,334 | 15.18% | 9.86% |
| `NAME_FAMILY_STATUS` | `Civil marriage` | 16,652 | 9.73% | 6,098 | 9.92% | 9.87% |
| `NAME_FAMILY_STATUS` | `Separated` | 10,988 | 6.42% | 4,008 | 6.52% | 8.27% |
| `NAME_FAMILY_STATUS` | `Widow` | 8,952 | 5.23% | 3,114 | 5.06% | 5.75% |
| `NAME_HOUSING_TYPE` | `House / apartment` | 151,916 | 88.73% | 54,377 | 88.42% | 7.78% |
| `NAME_HOUSING_TYPE` | `With parents` | 8,263 | 4.83% | 3,071 | 4.99% | 11.80% |
| `NAME_HOUSING_TYPE` | `Municipal apartment` | 6,225 | 3.64% | 2,290 | 3.72% | 8.35% |
| `NAME_HOUSING_TYPE` | `Rented apartment` | 2,734 | 1.60% | 1,003 | 1.63% | 12.95% |
| `NAME_INCOME_TYPE` | `Working` | 88,268 | 51.56% | 32,460 | 52.78% | 9.55% |
| `NAME_INCOME_TYPE` | `Commercial associate` | 40,007 | 23.37% | 14,253 | 23.18% | 7.52% |
| `NAME_INCOME_TYPE` | `Pensioner` | 30,895 | 18.05% | 10,560 | 17.17% | 5.42% |
| `NAME_INCOME_TYPE` | `State servant` | 12,007 | 7.01% | 4,215 | 6.85% | 5.89% |
| `OCCUPATION_TYPE` | `Other` | 53,745 | 31.39% | 18,734 | 30.46% | 6.55% |
| `OCCUPATION_TYPE` | `Laborers` | 30,723 | 17.95% | 11,490 | 18.68% | 10.40% |
| `OCCUPATION_TYPE` | `Sales staff` | 17,793 | 10.39% | 6,604 | 10.74% | 9.64% |
| `OCCUPATION_TYPE` | `Core staff` | 15,271 | 8.92% | 5,437 | 8.84% | 6.36% |
| `OCCUPATION_TYPE` | `Managers` | 11,855 | 6.92% | 4,245 | 6.90% | 6.12% |
| `OCCUPATION_TYPE` | `Drivers` | 10,353 | 6.05% | 3,844 | 6.25% | 11.74% |
| `OCCUPATION_TYPE` | `High skill tech staff` | 6,385 | 3.73% | 2,219 | 3.61% | 6.01% |
| `OCCUPATION_TYPE` | `Accountants` | 5,506 | 3.22% | 1,882 | 3.06% | 4.61% |
| `OCCUPATION_TYPE` | `Medicine staff` | 4,744 | 2.77% | 1,668 | 2.71% | 6.64% |
| `OCCUPATION_TYPE` | `Security staff` | 3,752 | 2.19% | 1,378 | 2.24% | 10.95% |
| `OCCUPATION_TYPE` | `Cooking staff` | 3,353 | 1.96% | 1,183 | 1.92% | 10.38% |
| `OCCUPATION_TYPE` | `Cleaning staff` | 2,567 | 1.50% | 951 | 1.55% | 9.47% |
| `ORGANIZATION_TYPE` | `Business Entity Type 3` | 37,943 | 22.16% | 13,634 | 22.17% | 9.36% |
| `ORGANIZATION_TYPE` | `XNA` | 30,898 | 18.05% | 10,565 | 17.18% | 5.42% |
| `ORGANIZATION_TYPE` | `Self-employed` | 21,340 | 12.46% | 7,949 | 12.93% | 10.10% |
| `ORGANIZATION_TYPE` | `Other` | 9,272 | 5.42% | 3,414 | 5.55% | 7.75% |
| `ORGANIZATION_TYPE` | `Medicine` | 6,272 | 3.66% | 2,180 | 3.54% | 6.60% |
| `ORGANIZATION_TYPE` | `Business Entity Type 2` | 5,923 | 3.46% | 2,116 | 3.44% | 8.75% |
| `ORGANIZATION_TYPE` | `Government` | 5,721 | 3.34% | 2,074 | 3.37% | 7.15% |
| `ORGANIZATION_TYPE` | `School` | 4,991 | 2.92% | 1,734 | 2.82% | 5.97% |
| `ORGANIZATION_TYPE` | `Trade: type 7` | 4,336 | 2.53% | 1,589 | 2.58% | 9.52% |
| `ORGANIZATION_TYPE` | `Kindergarten` | 3,866 | 2.26% | 1,379 | 2.24% | 6.96% |
| `ORGANIZATION_TYPE` | `Construction` | 3,700 | 2.16% | 1,465 | 2.38% | 10.86% |
| `ORGANIZATION_TYPE` | `Business Entity Type 1` | 3,322 | 1.94% | 1,193 | 1.94% | 8.49% |
| `ORGANIZATION_TYPE` | `Transport: type 4` | 3,004 | 1.75% | 1,105 | 1.80% | 9.49% |
| `ORGANIZATION_TYPE` | `Industry: type 9` | 1,893 | 1.11% | 677 | 1.10% | 6.13% |
| `ORGANIZATION_TYPE` | `Trade: type 3` | 1,885 | 1.10% | 769 | 1.25% | 10.08% |
| `ORGANIZATION_TYPE` | `Industry: type 3` | 1,833 | 1.07% | 672 | 1.09% | 10.53% |
| `ORGANIZATION_TYPE` | `Security` | 1,816 | 1.06% | 682 | 1.11% | 10.46% |

---

## 4. Univariate Predictive Power Ranking (Numeric Features + Cleaned `DAYS_EMPLOYED`)

| Rank | Feature | Valid N | Missing % | Raw ROC-AUC | Effective ROC-AUC | Abs Gini | Pearson Corr |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `EXT_SOURCE_3` | 116,616 | 31.88% | 0.3204 | **0.6796** | 0.3591 | -0.1783 |
| 2 | `EXT_SOURCE_1` | 52,274 | 69.47% | 0.3353 | **0.6647** | 0.3294 | -0.1540 |
| 3 | `EXT_SOURCE_2` | 170,833 | 0.22% | 0.3418 | **0.6582** | 0.3164 | -0.1626 |
| 4 | `DAYS_BIRTH` | 171,202 | 0.00% | 0.5844 | **0.5844** | 0.1688 | +0.0795 |
| 5 | `DAYS_EMPLOYED_CLEAN` | 140,304 | 18.05% | 0.5807 | **0.5807** | 0.1615 | +0.0736 |
| 6 | `OWN_CAR_AGE` | 58,210 | 66.00% | 0.5595 | **0.5595** | 0.1189 | +0.0400 |
| 7 | `DAYS_ID_PUBLISH` | 171,202 | 0.00% | 0.5568 | **0.5568** | 0.1136 | +0.0526 |
| 8 | `DAYS_LAST_PHONE_CHANGE` | 171,202 | 0.00% | 0.5565 | **0.5565** | 0.1130 | +0.0552 |
| 9 | `REGION_RATING_CLIENT` | 171,202 | 0.00% | 0.5481 | **0.5481** | 0.0962 | +0.0590 |
| 10 | `DAYS_REGISTRATION` | 171,202 | 0.00% | 0.5426 | **0.5426** | 0.0853 | +0.0417 |
| 11 | `AMT_GOODS_PRICE` | 171,202 | 0.00% | 0.4641 | **0.5359** | 0.0717 | -0.0420 |
| 12 | `REGION_POPULATION_RELATIVE` | 171,202 | 0.00% | 0.4650 | **0.5350** | 0.0700 | -0.0383 |
| 13 | `FLAG_EMP_PHONE` | 171,202 | 0.00% | 0.5322 | **0.5322** | 0.0644 | +0.0456 |
| 14 | `DAYS_EMPLOYED` | 171,202 | 0.00% | 0.5256 | **0.5256** | 0.0511 | -0.0446 |
| 15 | `FLAG_WORK_PHONE` | 171,202 | 0.00% | 0.5214 | **0.5214** | 0.0427 | +0.0291 |
| 16 | `AMT_CREDIT` | 171,202 | 0.00% | 0.4788 | **0.5212** | 0.0424 | -0.0327 |
| 17 | `AMT_REQ_CREDIT_BUREAU_YEAR` | 148,086 | 13.50% | 0.5205 | **0.5205** | 0.0410 | +0.0197 |
| 18 | `AMT_INCOME_TOTAL` | 171,202 | 0.00% | 0.4818 | **0.5182** | 0.0363 | -0.0216 |
| 19 | `CNT_CHILDREN` | 171,202 | 0.00% | 0.5167 | **0.5167** | 0.0335 | +0.0180 |
| 20 | `AMT_REQ_CREDIT_BUREAU_QRT` | 148,086 | 13.50% | 0.4930 | **0.5070** | 0.0141 | -0.0031 |
| 21 | `CNT_FAM_MEMBERS` | 171,200 | 0.00% | 0.5062 | **0.5062** | 0.0125 | +0.0080 |
| 22 | `AMT_REQ_CREDIT_BUREAU_MON` | 148,086 | 13.50% | 0.4940 | **0.5060** | 0.0120 | -0.0142 |
| 23 | `AMT_ANNUITY` | 171,202 | 0.00% | 0.4977 | **0.5023** | 0.0047 | -0.0146 |
| 24 | `AMT_REQ_CREDIT_BUREAU_HOUR` | 148,086 | 13.50% | 0.5001 | **0.5001** | 0.0003 | +0.0006 |
| 25 | `FLAG_MOBIL` | 171,202 | 0.00% | 0.5000 | **0.5000** | 0.0000 | +0.0007 |

---

## 5. Adversarial Validation (Train vs Test Covariate Shift Audit)

- **5-Fold OOF Adversarial ROC-AUC**: **`0.5147`**
- **Fold ROC-AUCs**: `[0.5129, 0.5162, 0.5122, 0.5181, 0.5147]`
- **Interpretation**: An OOF ROC-AUC near `0.50` confirms that Train (`171,202` rows) and Test (`61,500` rows) are drawn from the exact same distribution with negligible covariate shift. Stratified 5-Fold Cross-Validation on `TARGET` is therefore well-aligned with the test distribution.

### Top 10 Features by Adversarial Gain Importance

| Rank | Feature | Mean Gain Importance |
| ---: | :--- | ---: |
| 1 | `ORGANIZATION_TYPE` | 7117.30 |
| 2 | `EXT_SOURCE_2` | 3865.37 |
| 3 | `EXT_SOURCE_3` | 3768.39 |
| 4 | `DAYS_ID_PUBLISH` | 2533.11 |
| 5 | `DAYS_REGISTRATION` | 2433.85 |
| 6 | `DAYS_EMPLOYED` | 2417.90 |
| 7 | `DAYS_BIRTH` | 2304.00 |
| 8 | `DAYS_LAST_PHONE_CHANGE` | 2223.38 |
| 9 | `OCCUPATION_TYPE` | 2152.42 |
| 10 | `EXT_SOURCE_1` | 2084.56 |

---

## 6. Technical Feature Engineering Specification for Phase 3

Based on the empirical findings above, Phase 3 (`src/features.py`) must implement the following deterministic Polars transformations:

1. **Sentinel Anomaly Treatment (`DAYS_EMPLOYED`)**:
   - Create binary indicator `DAYS_EMPLOYED_ANOM = (pl.col('DAYS_EMPLOYED') == 365243).cast(pl.Int8)`.
   - Replace `365243` with `None` (`null`) in `DAYS_EMPLOYED` before computing any ratios or differences, improving univariate ROC-AUC from `0.5256` to `0.5807` (`DAYS_EMPLOYED_CLEAN`).
2. **Demographic & Temporal Ratios (Positive Years & Fractions of Adult Life)**:
   - Convert negative day counters (`DAYS_BIRTH`, `DAYS_EMPLOYED`, `DAYS_REGISTRATION`, `DAYS_ID_PUBLISH`, `DAYS_LAST_PHONE_CHANGE`) to positive years (`/ -365.25`).
   - Compute `DAYS_EMPLOYED_PERC = DAYS_EMPLOYED / DAYS_BIRTH` (ratio of employed life to age), `ID_PUBLISH_TO_BIRTH_RATIO`, `REGISTRATION_TO_BIRTH_RATIO`, and `CAR_TO_BIRTH_RATIO = OWN_CAR_AGE / AGE_YEARS`.
3. **Financial Credit & Affordability Ratios**:
   - `CREDIT_INCOME_PERCENT = AMT_CREDIT / AMT_INCOME_TOTAL` (debt burden relative to annual income).
   - `ANNUITY_INCOME_PERCENT = AMT_ANNUITY / AMT_INCOME_TOTAL` (debt service-to-income ratio).
   - `CREDIT_TERM = AMT_ANNUITY / AMT_CREDIT` (implied payment rate / inverse loan duration; univariate AUC rises significantly when combined with `EXT_SOURCE_*`).
   - `CREDIT_TO_GOODS_RATIO = AMT_CREDIT / AMT_GOODS_PRICE` and `CREDIT_MINUS_GOODS = AMT_CREDIT - AMT_GOODS_PRICE` (financing markup / insurance add-on indicator, since `AMT_CREDIT > AMT_GOODS_PRICE` has higher default risk).
   - `INCOME_PER_PERSON = AMT_INCOME_TOTAL / CNT_FAM_MEMBERS` and `CHILDREN_RATIO = CNT_CHILDREN / CNT_FAM_MEMBERS`.
4. **`EXT_SOURCE` Aggregations & Non-Linear Interactions**:
   - `EXT_SOURCE_3` (`AUC = 0.6796`), `EXT_SOURCE_1` (`AUC = 0.6647`), and `EXT_SOURCE_2` (`AUC = 0.6582`) are by far the strongest predictors.
   - Compute horizontal row statistics across `[EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3]`: `EXT_SOURCE_MEAN`, `EXT_SOURCE_MIN`, `EXT_SOURCE_MAX`, `EXT_SOURCE_STD`, `EXT_SOURCE_PROD`, weighted linear combinations, and pairwise products (`EXT_1 * EXT_2`, `EXT_2 * EXT_3`, `EXT_1 * EXT_3`), plus interactions with `AGE_YEARS` and `CREDIT_TERM`.
5. **Missingness Indicators & Bureau Enquiry Totals**:
   - Explicit missing value count across `EXT_SOURCE_*` and `OCCUPATION_TYPE` (`MISSING_COUNT`).
   - Total credit bureau inquiries `TOTAL_BUREAU_REQS` summing `AMT_REQ_CREDIT_BUREAU_HOUR/MON/QRT/YEAR`.
6. **Categorical Sanitization & Out-of-Fold Target Encoding**:
   - Consolidate anomalous/rare categories (`CODE_GENDER == 'XNA'`, `NAME_FAMILY_STATUS == 'Unknown'`, `NAME_INCOME_TYPE` rare classes) or apply smoothed Out-of-Fold (OOF) Target Encoding and GroupBy aggregations (`mean`/`std` of `EXT_SOURCE_*` and `CREDIT_TERM` by `ORGANIZATION_TYPE`, `OCCUPATION_TYPE`, `NAME_EDUCATION_TYPE`, and `CODE_GENDER`).
