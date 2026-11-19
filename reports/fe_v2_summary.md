# Feature Engineering v2 Consolidation Summary

## 1. Consolidated Outcome

- **Promoted Ablations Applied**: `B1`
- **Baseline OOF ROC-AUC**: `0.758333` (std `0.003298`)
- **Unpruned FE v2 OOF ROC-AUC**: `0.759272` (std `0.003240`)
- **Final Consolidated OOF ROC-AUC**: `0.759841` (std `0.003595`, delta vs baseline `+0.001508`)
- **C1 Pruning Verdict**: `PROMOTED (ADOPTED)`

## 2. Atomic Ablation Results (A1, A2, B1, B2, C1)

| Test | Description | OOF ROC-AUC | Delta vs Baseline | Fold Std | Features Delta | Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| A1 | Organization & Contract-Income Group Aggregations | 0.758195 | -0.000138 | 0.003134 | +18 | REJECTED |
| A2 | External Source Divergences, Payment & Regional Signals | 0.758035 | -0.000298 | 0.003758 | +12 | REJECTED |
| B1 | Leakage-Free OOF Imputation of EXT_SOURCE_1 & EXT_SOURCE_3 | 0.759272 | +0.000939 | 0.003240 | +7 | PROMOTED |
| B2 | Leakage-Free OOF k-NN Target & Distance Features | 0.757308 | -0.001025 | 0.002608 | +6 | REJECTED |
| C1 | Feature Pruning (zero_gain) | 0.759841 | +0.001508 | 0.003595 | -6 | PROMOTED (ADOPTED) |

## 3. C1 Feature Pruning Trials

| Strategy | Dropped Columns | Remaining Predictors | OOF ROC-AUC | Delta vs Unpruned | Fold Std | Adopted |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `zero_gain` | 6 | 170 | 0.759841 | +0.000569 | 0.003595 | True |
| `bottom_pct_non_original` | 16 | 160 | 0.759347 | +0.000075 | 0.002862 | True |

## 4. Persisted FE v2 Dataset Versions

| Dataset | Path | Shape | SHA-256 |
| :--- | :--- | :--- | :--- |
| `train_fe_v2` | `data/processed/train_fe_v2.parquet` | `171202x172` | `882b09609f7d1392d8263a3bdbf4ae13fcd57fb75f0a056e5c6fc0c709e9a51f` |
| `test_fe_v2` | `data/processed/test_fe_v2.parquet` | `61500x171` | `0640133c0a88ccb9475ebb14f7b981e11b758f98613bc0581a32f73c0737bf15` |
