# Home Credit Default Risk: Regime-Aware Meta-Stacking & MLOps Pipeline

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Polars](https://img.shields.io/badge/Data-Polars%20%2B%20Parquet-CD792C)](pyproject.toml)
[![MLflow](https://img.shields.io/badge/Tracking-MLflow-0194E2?logo=mlflow&logoColor=white)](src/utils/mlflow_tracking.py)
[![Optuna](https://img.shields.io/badge/Tuning-Optuna-2563EB)](pyproject.toml)
[![Pytest](https://img.shields.io/badge/Tests-21%20Test%20Suites-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=astral&logoColor=white)](uv.lock)

Modular **Machine Learning & MLOps** pipeline developed for the **GCI Global Home Credit Default Risk Competition**, achieving **Rank #1,013 of 9,001 (Top 11.3%)** on `171,202` train / `61,500` test applications. Rather than relying on monolithic notebooks or unvalidated feature dumps, this repository implements an **evidence-gated ablation harness**, **leakage-free Out-of-Fold (OOF) imputation**, **MLflow experiment tracking**, **Optuna hyperparameter optimization**, and a **Regime-Aware Expert Meta-Ensemble (`logit_stacking`)** backed by **21 `pytest` suites**.

**Key Feature Engineering (`src/features.py`, `src/features_v2.py`):** 170 pruned predictors built with Polars/Parquet, combining financial burden ratios (`CREDIT_TO_ANNUITY`, `CREDIT_TO_GOODS`, `ANNUITY_TO_GOODS`), employment/age dynamics, informative missingness flags, and leakage-free OOF imputation of `EXT_SOURCE_1`/`EXT_SOURCE_3`.

> **Branch note:** This `main` branch holds the curated, production-oriented ML codebase and experiment reports. Original competition starter notebooks and raw logs are preserved in the `dev` branch.

---

## 1. Progressive Modeling Results (5-Fold Stratified OOF)

Every architectural decision was gated against strict 5-Fold Stratified Out-of-Fold **ROC-AUC** without target leakage:

| Stage / Model | Description | 5-Fold OOF ROC-AUC | Delta vs. Tutorial | Decision |
| :--- | :--- | ---: | ---: | :--- |
| **Tutorial Benchmark** | 5 baseline features (`LightGBM`) | `0.727986` | — | Reference |
| **Baseline FE v1** | 169 domain & aggregation features (`LightGBM`) | `0.758333` | `+0.030347` | Promoted |
| **FE v2 Consolidated** | Leakage-free OOF `EXT_SOURCE` imputation (`B1`) + `zero_gain` pruning (`C1`, 170 features) | `0.759841` | `+0.031855` | Promoted |
| **LightGBM v3 (Optuna)** | Tuned GBDT on FE v2 (`train_fe_v2.parquet`) | `0.762473` | `+0.034487` | Base Learner |
| **XGBoost v3 (Optuna)** | Tuned GBDT on FE v2 | `0.763932` | `+0.035946` | Base Learner |
| **CatBoost v3 (Optuna)** | Tuned GBDT on FE v2 | `0.764089` | `+0.036103` | Base Learner |
| **M0 Ensemble** | 3-GBDT Weighted Rank Averaging | `0.765243` | `+0.037257` | Benchmark |
| **M1 Champion (`logit_stacking`)** | **6-Signal Expert Meta-Ensemble (3 GBDTs + 3 Regime Experts)** | **`0.765593`** | **`+0.037607`** | **Champion** |
| **M2 Candidate (+ Isolated MLP)** | M1 + Isolated `MLPClassifier` (`0.742802` solo) | `0.765582` | `+0.037596` | Rejected (Gate) |

### Evidence-Gated Feature Ablation Harness (`src/experiments/`)
| Experiment | Hypothesis | OOF ROC-AUC | Delta vs. Baseline | Verdict |
| :--- | :--- | ---: | ---: | :--- |
| `A1` | Organization & Contract-Income Group Aggregations (+18 feats) | `0.758195` | `-0.000138` | Rejected |
| `A2` | External Source Divergences, Payment & Regional Signals (+12 feats) | `0.758035` | `-0.000298` | Rejected |
| `B1` | Leakage-Free OOF Imputation of `EXT_SOURCE_1` & `EXT_SOURCE_3` (+7 feats) | `0.759272` | `+0.000939` | **Promoted** |
| `B2` | Leakage-Free OOF k-NN Target & Distance Features (+6 feats) | `0.757308` | `-0.001025` | Rejected |
| `C1` | `zero_gain` Feature Pruning (-6 zero-gain features) | `0.759841` | `+0.001508` | **Promoted** |

---

## 2. Regime-Aware Architecture & Economic Implications

In consumer lending, global credit models degrade significantly on **thin-file** or **structurally missing** sub-populations (e.g., applicants lacking external credit bureau scores or showing employment anomalies).

To address this without sacrificing global ranking quality:
- **Regime Experts (`src/models/train_no_ext_expert.py`, `src/models/train_regime_experts.py`):** Dedicated specialist models trained for three high-risk structural regimes:
  1. `No-EXT Expert` (`0.715761` OOF AUC): scoring applicants without external bureau signals.
  2. `Employed Anom Expert` (`0.760217` OOF AUC): handling employment tenure anomalies (`DAYS_EMPLOYED` sentinel patterns).
  3. `Bureau Missing Expert` (`0.758726` OOF AUC): capturing applicants with missing credit bureau records.
- **Business Impact:** Combining 3 tuned GBDTs with 3 regime specialists via `logit_stacking` lifts OOF ROC-AUC to **`0.765593`** (`+0.002853` over ML-02 reference), directly improving default separation on incomplete-data segments—reducing **Expected Credit Loss (ECL)** and approval/rejection bias for underbanked applicants.
- **Disciplined Gating:** An isolated `MLPClassifier` (`M2`) was tested against a pre-registered promotion gate (`+0.000050` minimum lift) and cleanly rejected (`-0.000011`), preventing unnecessary inference complexity.

---

## 3. MLOps & Engineering Practices

- **Data Lineage & Integrity:** Processed Parquet datasets (`train_fe_v2.parquet`, `test_fe_v2.parquet`) tracked with **SHA-256** fingerprints in `reports/`.
- **Experiment Tracking:** Centralized `MLflow` logging (`src/utils/mlflow_tracking.py`) for metrics, hyperparameters, and model artifacts.
- **Modular Codebase & Quality Gates:** Managed with `uv`, linted with `ruff`, and verified by **21 `pytest` suites** covering EDA, feature pipelines, leakage checks, ablation harness, model trainers, and ensembling.

---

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

---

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
