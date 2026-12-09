# Home Credit Default Risk: Regime-Aware Meta-Stacking & MLOps Pipeline

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Polars](https://img.shields.io/badge/Data-Polars%20%2B%20Parquet-CD792C)](pyproject.toml)
[![MLflow](https://img.shields.io/badge/Tracking-MLflow-0194E2?logo=mlflow&logoColor=white)](src/utils/mlflow_tracking.py)
[![Optuna](https://img.shields.io/badge/Tuning-Optuna-2563EB)](pyproject.toml)
[![Pytest](https://img.shields.io/badge/Tests-21%20Test%20Suites-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=astral&logoColor=white)](uv.lock)

Modular ML and MLOps pipeline for consumer credit default prediction (`171,202` train and `61,500` test applications), lifting 5-fold OOF ROC-AUC by `+0.0376` (`0.7280` to `0.7656`). The codebase prioritizes modular, leakage-free engineering and complexity gates over leaderboard-only heuristics, combining an evidence-gated ablation harness, OOF imputation, `MLflow` tracking, `Optuna` tuning, a regime-aware meta-ensemble (`logit_stacking`), and 21 `pytest` suites. Validated externally in the GCI Global Home Credit competition (Top 12% of 9,001 participants).

Feature engineering (`src/features.py`, `src/features_v2.py`) builds 170 pruned predictors in `Polars`/`Parquet`, combining financial burden ratios (`CREDIT_TO_ANNUITY`, `CREDIT_TO_GOODS`, `ANNUITY_TO_GOODS`), employment and age dynamics, informative missingness flags, and leakage-free OOF imputation of `EXT_SOURCE_1` and `EXT_SOURCE_3`.

> Branch note: `main` holds the curated ML codebase and experiment reports. Original competition starter notebooks and raw logs remain in `dev`.

## 1. Progressive Modeling Results (5-Fold Stratified OOF)

Every feature and modeling change was gated against 5-fold stratified OOF ROC-AUC without target leakage:

| Stage / Model | Description | 5-Fold OOF ROC-AUC | Delta vs. Tutorial | Decision |
| :--- | :--- | ---: | ---: | :--- |
| Tutorial Benchmark | 5 baseline features (`LightGBM`) | `0.727986` | - | Reference |
| Baseline FE v1 | 169 domain & aggregation features (`LightGBM`) | `0.758333` | `+0.030347` | Promoted |
| FE v2 Consolidated | Leakage-free OOF `EXT_SOURCE` imputation (`B1`) + `zero_gain` pruning (`C1`, 170 features) | `0.759841` | `+0.031855` | Promoted |
| LightGBM v3 (Optuna) | Tuned GBDT on FE v2 (`train_fe_v2.parquet`) | `0.762473` | `+0.034487` | Base Learner |
| XGBoost v3 (Optuna) | Tuned GBDT on FE v2 | `0.763932` | `+0.035946` | Base Learner |
| CatBoost v3 (Optuna) | Tuned GBDT on FE v2 | `0.764089` | `+0.036103` | Base Learner |
| M0 Ensemble | 3-GBDT Weighted Rank Averaging | `0.765243` | `+0.037257` | Benchmark |
| M1 Champion (`logit_stacking`) | 6-Signal Expert Meta-Ensemble (3 GBDTs + 3 Regime Experts) | `0.765593` | `+0.037607` | Champion |
| M2 Candidate (+ Isolated MLP) | M1 + Isolated `MLPClassifier` (`0.742802` solo) | `0.765582` | `+0.037596` | Rejected (Gate) |

### Evidence-Gated Feature Ablation Harness (`src/experiments/`)

| Experiment | Hypothesis | OOF ROC-AUC | Delta vs. Baseline | Verdict |
| :--- | :--- | ---: | ---: | :--- |
| `A1` | Organization & Contract-Income Group Aggregations (+18 feats) | `0.758195` | `-0.000138` | Rejected |
| `A2` | External Source Divergences, Payment & Regional Signals (+12 feats) | `0.758035` | `-0.000298` | Rejected |
| `B1` | Leakage-Free OOF Imputation of `EXT_SOURCE_1` & `EXT_SOURCE_3` (+7 feats) | `0.759272` | `+0.000939` | Promoted |
| `B2` | Leakage-Free OOF k-NN Target & Distance Features (+6 feats) | `0.757308` | `-0.001025` | Rejected |
| `C1` | `zero_gain` Feature Pruning (-6 zero-gain features) | `0.759841` | `+0.001508` | Promoted |

## 2. Regime-Aware Architecture & Economic Implications

In consumer lending, global credit models lose ranking accuracy on thin-file or structurally missing sub-populations (for example, `No-EXT` applicants score `0.7158` OOF AUC versus `0.7656` globally).

To handle these segments without hurting global performance, `src/models/train_no_ext_expert.py` and `src/models/train_regime_experts.py` train three regime specialists:
1. `No-EXT Expert` (`0.715761` OOF AUC) for applicants without external bureau signals.
2. `Employed Anom Expert` (`0.760217` OOF AUC) for employment tenure sentinel anomalies (`DAYS_EMPLOYED`).
3. `Bureau Missing Expert` (`0.758726` OOF AUC) for applicants missing credit bureau records.

Stacking the 3 tuned GBDTs with these 3 specialists via `logit_stacking` lifts OOF ROC-AUC to `0.765593` (`+0.002853` over the ML-02 reference). Better default separation on incomplete-data slices helps cut Expected Credit Loss (ECL) and lowers approval/rejection bias for underbanked applicants. An isolated `MLPClassifier` (`M2`) was also tested against a pre-registered promotion gate (`+0.000050` minimum lift) and rejected (`-0.000011`) to avoid extra inference overhead.

## 3. MLOps & Engineering Practices

Processed Parquet datasets (`train_fe_v2.parquet`, `test_fe_v2.parquet`) are tracked with SHA-256 fingerprints in `reports/`. `src/utils/mlflow_tracking.py` logs metrics, hyperparameters, and model artifacts to `MLflow`. The project is managed with `uv`, linted with `ruff`, and tested across 21 `pytest` modules covering EDA, feature pipelines, leakage checks, the ablation harness, model trainers, and ensembling.

## 4. Repository Structure

```text
.
├── src/
│   ├── eda.py                      # Automated EDA & missingness diagnostics
│   ├── validation.py               # Stratified 5-fold CV & slice stress-testing
│   ├── features.py                 # FE v1 pipeline (Polars/Parquet)
│   ├── features_v2.py              # Consolidated FE v2 (B1 + C1 pruning)
│   ├── train_baseline.py           # Baseline LightGBM training & evaluation
│   ├── experiments/                # Atomic ablation harness (A1, A2, B1, B2, C1)
│   ├── models/                     # Optuna GBDTs (LGBM/XGB/CatBoost), MLP & Regime Experts
│   ├── ensemble.py                 # M0/M1/M2 baseline blending
│   ├── ensemble_v3.py              # Champion M1 logit_stacking + M2 MLP gate
│   └── utils/mlflow_tracking.py    # MLflow experiment tracking wrapper
├── tests/                          # 21 pytest unit & pipeline integration test modules
├── reports/                        # Markdown summaries & JSON metrics for every stage
├── HomeCredit_columns_description.xlsx
├── pyproject.toml
└── uv.lock
```

## 5. Reproducibility & Setup

```bash
# 1. Clone and sync deterministic environment
git clone https://github.com/mpueblarivera/home-credit-competition.git
cd home-credit-competition
uv sync

# 2. Run test suite and linter
uv run pytest -q
uv run ruff check src tests

# 3. Download competition data from Kaggle into input/
#    Dataset: https://www.kaggle.com/c/home-credit-default-risk/overview/description
#    (Place application_train.csv and application_test.csv inside input/)

# 4. Execute final meta-ensemble pipeline
uv run python -m src.ensemble_v3
```
