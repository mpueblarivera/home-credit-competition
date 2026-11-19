"""Multi-family ensembling, linear diversity experiment, and official submission generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

from src.train_baseline import validate_submission_against_sample
from src.utils.mlflow_tracking import (
    init_mlflow_run,
    log_dataset_version,
    log_existing_file_artifact,
    log_figures_as_artifacts,
    write_and_log_artifact,
)
from src.validation import CVConfig, get_cv_splits

matplotlib.use("Agg")

BASELINE_OOF_ROC_AUC = 0.758333
LINEAR_PROMOTION_MARGIN = 0.00005

NUMERIC_POLARS_DTYPES = (
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
    pl.Float32,
    pl.Float64,
    pl.Boolean,
)


def load_and_align_gbdt_predictions(
    output_dir: str | Path = "output",
) -> dict[str, Any]:
    """Load OOF and test predictions for LightGBM, CatBoost, and XGBoost and verify alignment."""
    out_path = Path(output_dir)
    model_specs = [
        ("lgbm", "oof_lgbm_optuna.parquet", "test_lgbm_optuna.parquet", "pred_lgbm"),
        ("catboost", "oof_catboost_optuna.parquet", "test_catboost_optuna.parquet", "pred_catboost"),
        ("xgb", "oof_xgb_optuna.parquet", "test_xgb_optuna.parquet", "pred_xgb"),
    ]

    oof_dfs: dict[str, pl.DataFrame] = {}
    test_dfs: dict[str, pl.DataFrame] = {}

    for name, oof_file, test_file, pred_col in model_specs:
        oof_df = pl.read_parquet(out_path / oof_file)
        test_df = pl.read_parquet(out_path / test_file)

        if "SK_ID_CURR" not in oof_df.columns or "TARGET" not in oof_df.columns:
            raise ValueError(f"OOF file {oof_file} missing SK_ID_CURR or TARGET.")
        if pred_col not in oof_df.columns or pred_col not in test_df.columns:
            raise ValueError(f"Prediction column {pred_col} missing in {name} outputs.")
        if "SK_ID_CURR" not in test_df.columns:
            raise ValueError(f"Test file {test_file} missing SK_ID_CURR.")

        oof_dfs[name] = oof_df
        test_dfs[name] = test_df

    ref_oof = oof_dfs["lgbm"]
    ref_test = test_dfs["lgbm"]
    ref_oof_ids = ref_oof["SK_ID_CURR"].to_numpy()
    ref_target = ref_oof["TARGET"].to_numpy().astype(np.int32)
    ref_test_ids = ref_test["SK_ID_CURR"].to_numpy()

    for name in ("catboost", "xgb"):
        if not np.array_equal(ref_oof_ids, oof_dfs[name]["SK_ID_CURR"].to_numpy()):
            raise ValueError(f"OOF SK_ID_CURR mismatch between lgbm and {name}.")
        if not np.array_equal(ref_target, oof_dfs[name]["TARGET"].to_numpy().astype(np.int32)):
            raise ValueError(f"OOF TARGET mismatch between lgbm and {name}.")
        if not np.array_equal(ref_test_ids, test_dfs[name]["SK_ID_CURR"].to_numpy()):
            raise ValueError(f"Test SK_ID_CURR mismatch between lgbm and {name}.")

    oof_matrix = np.column_stack(
        [
            oof_dfs["lgbm"]["pred_lgbm"].to_numpy().astype(np.float64),
            oof_dfs["catboost"]["pred_catboost"].to_numpy().astype(np.float64),
            oof_dfs["xgb"]["pred_xgb"].to_numpy().astype(np.float64),
        ]
    )
    test_matrix = np.column_stack(
        [
            test_dfs["lgbm"]["pred_lgbm"].to_numpy().astype(np.float64),
            test_dfs["catboost"]["pred_catboost"].to_numpy().astype(np.float64),
            test_dfs["xgb"]["pred_xgb"].to_numpy().astype(np.float64),
        ]
    )

    return {
        "model_names": ["lgbm", "catboost", "xgb"],
        "oof_ids": ref_oof_ids,
        "y_true": ref_target,
        "test_ids": ref_test_ids,
        "oof_matrix": oof_matrix,
        "test_matrix": test_matrix,
    }


def compute_spearman_correlation_matrix(
    pred_matrix: np.ndarray,
    model_names: list[str],
) -> dict[str, dict[str, float]]:
    """Compute pairwise Spearman rank correlation matrix for model predictions."""
    corr_res = spearmanr(pred_matrix, axis=0)
    corr_arr = np.asarray(corr_res.statistic, dtype=np.float64)
    if corr_arr.ndim == 0:
        corr_arr = np.array([[1.0, float(corr_arr)], [float(corr_arr), 1.0]])

    matrix_dict: dict[str, dict[str, float]] = {}
    for i, name_i in enumerate(model_names):
        matrix_dict[name_i] = {}
        for j, name_j in enumerate(model_names):
            matrix_dict[name_i][name_j] = float(corr_arr[i, j])
    return matrix_dict


def _fit_simplex_logloss_weights(p_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Fit non-negative weights summing to 1 by minimizing OOF log-loss."""
    n_models = p_train.shape[1]
    init_w = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    p_clipped = np.clip(p_train, 1e-6, 1.0 - 1e-6)

    def objective(weights: np.ndarray) -> float:
        blended = np.clip(p_clipped @ weights, 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_train, blended))

    result = minimize(
        objective,
        x0=init_w,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"maxiter": 500, "ftol": 1e-9},
    )
    weights = np.clip(result.x, 0.0, 1.0)
    total = float(np.sum(weights))
    return weights / total if total > 0.0 else init_w


def _fit_simplex_auc_weights(p_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Fit non-negative simplex weights maximizing ROC-AUC via Powell optimization."""
    n_models = p_train.shape[1]
    init_logits = np.zeros(n_models, dtype=np.float64)

    def _softmax(raw: np.ndarray) -> np.ndarray:
        shifted = raw - np.max(raw)
        exp_w = np.exp(shifted)
        return exp_w / np.sum(exp_w)

    def objective(raw: np.ndarray) -> float:
        w = _softmax(raw)
        score = roc_auc_score(y_train, p_train @ w)
        return float(-score)

    result = minimize(
        objective,
        x0=init_logits,
        method="Powell",
        options={"maxiter": 400, "ftol": 1e-6},
    )
    return _softmax(result.x)


def _to_normalized_ranks(matrix: np.ndarray) -> np.ndarray:
    """Convert each column of a prediction matrix to uniform (0, 1) ranks."""
    n_rows = matrix.shape[0]
    ranked = np.empty_like(matrix, dtype=np.float64)
    for col_idx in range(matrix.shape[1]):
        ranked[:, col_idx] = rankdata(matrix[:, col_idx], method="average") / (n_rows + 1.0)
    return ranked


def _to_logits(matrix: np.ndarray) -> np.ndarray:
    """Convert probability predictions to clipped log-odds."""
    return logit(np.clip(matrix, 1e-6, 1.0 - 1e-6))


def evaluate_gbdt_ensembles(
    oof_matrix: np.ndarray,
    test_matrix: np.ndarray,
    y_true: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Evaluate Weighted Blend, Rank Averaging, and Logit Stacking strictly Out-Of-Fold."""
    n_train = oof_matrix.shape[0]
    n_test = test_matrix.shape[0]
    n_folds = len(splits)

    # 1. Weighted Probability Blend (SLSQP LogLoss on OOF train folds)
    blend_oof = np.zeros(n_train, dtype=np.float64)
    blend_test_folds = np.zeros((n_folds, n_test), dtype=np.float64)
    blend_weights_list: list[list[float]] = []

    # 2. Weighted Rank Averaging (Powell AUC on OOF train fold ranks)
    rank_oof = np.zeros(n_train, dtype=np.float64)
    rank_test_folds = np.zeros((n_folds, n_test), dtype=np.float64)
    rank_weights_list: list[list[float]] = []
    test_ranks = _to_normalized_ranks(test_matrix)

    # 3. Logistic Regression Stacking on logits
    stack_oof = np.zeros(n_train, dtype=np.float64)
    stack_test_folds = np.zeros((n_folds, n_test), dtype=np.float64)
    stack_coefs_list: list[list[float]] = []

    oof_logits = _to_logits(oof_matrix)
    test_logits = _to_logits(test_matrix)

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        y_tr = y_true[tr_idx]

        # Strategy 1: Weighted Probability Blend
        w_blend = _fit_simplex_logloss_weights(oof_matrix[tr_idx], y_tr)
        blend_weights_list.append([float(x) for x in w_blend])
        blend_oof[val_idx] = oof_matrix[val_idx] @ w_blend
        blend_test_folds[fold_idx] = test_matrix @ w_blend

        # Strategy 2: Weighted Rank Averaging
        tr_ranks = _to_normalized_ranks(oof_matrix[tr_idx])
        val_ranks = _to_normalized_ranks(oof_matrix[val_idx])
        w_rank = _fit_simplex_auc_weights(tr_ranks, y_tr)
        rank_weights_list.append([float(x) for x in w_rank])
        rank_oof[val_idx] = val_ranks @ w_rank
        rank_test_folds[fold_idx] = test_ranks @ w_rank

        # Strategy 3: Logistic Regression Stacking
        meta_clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        meta_clf.fit(oof_logits[tr_idx], y_tr)
        stack_coefs_list.append([float(x) for x in meta_clf.coef_[0]])
        stack_oof[val_idx] = meta_clf.predict_proba(oof_logits[val_idx])[:, 1]
        stack_test_folds[fold_idx] = meta_clf.predict_proba(test_logits)[:, 1]

    strategies = {
        "weighted_prob_blend": {
            "oof_preds": blend_oof,
            "test_preds": np.mean(blend_test_folds, axis=0),
            "oof_auc": float(roc_auc_score(y_true, blend_oof)),
            "mean_weights": [float(x) for x in np.mean(blend_weights_list, axis=0)],
        },
        "weighted_rank_avg": {
            "oof_preds": rank_oof,
            "test_preds": np.mean(rank_test_folds, axis=0),
            "oof_auc": float(roc_auc_score(y_true, rank_oof)),
            "mean_weights": [float(x) for x in np.mean(rank_weights_list, axis=0)],
        },
        "logit_stacking": {
            "oof_preds": stack_oof,
            "test_preds": np.mean(stack_test_folds, axis=0),
            "oof_auc": float(roc_auc_score(y_true, stack_oof)),
            "mean_coefs": [float(x) for x in np.mean(stack_coefs_list, axis=0)],
        },
    }

    best_name = max(strategies, key=lambda k: strategies[k]["oof_auc"])
    return {
        "strategies": strategies,
        "best_strategy": best_name,
        "best_oof_auc": float(strategies[best_name]["oof_auc"]),
        "best_oof_preds": strategies[best_name]["oof_preds"],
        "best_test_preds": strategies[best_name]["test_preds"],
    }


def _extract_numeric_matrix(df: pl.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Convert selected Polars numeric columns to a float64 NumPy array with infs mapped to NaN."""
    arr = df.select([pl.col(c).cast(pl.Float64) for c in feature_cols]).to_numpy()
    return np.where(np.isfinite(arr), arr, np.nan)


def train_linear_oof_cv(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> dict[str, Any]:
    """Train 5-fold LogisticRegression diversity model on numeric v2 features."""
    numeric_cols = [
        col
        for col, dtype in train_df.schema.items()
        if col not in ("SK_ID_CURR", "TARGET") and dtype in NUMERIC_POLARS_DTYPES
    ]
    if not numeric_cols:
        raise ValueError("No numeric feature columns found for linear model.")

    x_train = _extract_numeric_matrix(train_df, numeric_cols)
    x_test = _extract_numeric_matrix(test_df, numeric_cols)
    y_train = train_df["TARGET"].to_numpy().astype(np.int32)

    oof_preds = np.zeros(train_df.height, dtype=np.float64)
    test_folds = np.zeros((len(splits), test_df.height), dtype=np.float64)
    fold_aucs: list[float] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "scaler",
                    QuantileTransformer(output_distribution="normal", random_state=seed),
                ),
                ("clf", LogisticRegression(C=0.1, max_iter=1000, solver="lbfgs")),
            ]
        )
        pipe.fit(x_train[tr_idx], y_train[tr_idx])
        val_pred = pipe.predict_proba(x_train[val_idx])[:, 1]
        oof_preds[val_idx] = val_pred
        test_folds[fold_idx] = pipe.predict_proba(x_test)[:, 1]
        fold_aucs.append(float(roc_auc_score(y_train[val_idx], val_pred)))

    return {
        "n_numeric_features": len(numeric_cols),
        "oof_preds": oof_preds,
        "test_preds": np.mean(test_folds, axis=0),
        "oof_auc": float(roc_auc_score(y_train, oof_preds)),
        "fold_aucs": fold_aucs,
    }


def evaluate_4model_stacking(
    oof_4m: np.ndarray,
    test_4m: np.ndarray,
    y_true: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Evaluate Out-Of-Fold LogisticRegression stacking over 3 GBDTs + Linear model."""
    oof_logits = _to_logits(oof_4m)
    test_logits = _to_logits(test_4m)

    stack_oof = np.zeros(oof_4m.shape[0], dtype=np.float64)
    stack_test_folds = np.zeros((len(splits), test_4m.shape[0]), dtype=np.float64)
    coefs_list: list[list[float]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        meta_clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        meta_clf.fit(oof_logits[tr_idx], y_true[tr_idx])
        coefs_list.append([float(x) for x in meta_clf.coef_[0]])
        stack_oof[val_idx] = meta_clf.predict_proba(oof_logits[val_idx])[:, 1]
        stack_test_folds[fold_idx] = meta_clf.predict_proba(test_logits)[:, 1]

    return {
        "oof_preds": stack_oof,
        "test_preds": np.mean(stack_test_folds, axis=0),
        "oof_auc": float(roc_auc_score(y_true, stack_oof)),
        "mean_coefs": [float(x) for x in np.mean(coefs_list, axis=0)],
    }


def build_ensemble_diagnostic_figures(
    model_names: list[str],
    corr_matrix: dict[str, dict[str, float]],
    model_aucs: dict[str, float],
    y_true: np.ndarray,
    final_oof_preds: np.ndarray,
    final_test_preds: np.ndarray,
    champion_label: str,
) -> dict[str, plt.Figure]:
    """Build 3 diagnostic Matplotlib figures for MLflow logging."""
    # 1. Spearman correlation heatmap
    corr_arr = np.array([[corr_matrix[r][c] for c in model_names] for r in model_names])
    fig1, ax1 = plt.subplots(figsize=(6, 5))
    im = ax1.imshow(corr_arr, vmin=0.85, vmax=1.0, cmap="YlGnBu")
    ax1.set_xticks(range(len(model_names)))
    ax1.set_yticks(range(len(model_names)))
    ax1.set_xticklabels([m.upper() for m in model_names])
    ax1.set_yticklabels([m.upper() for m in model_names])
    for i in range(len(model_names)):
        for j in range(len(model_names)):
            ax1.text(
                j,
                i,
                f"{corr_arr[i, j]:.4f}",
                ha="center",
                va="center",
                color="black" if corr_arr[i, j] < 0.94 else "white",
                fontsize=10,
            )
    fig1.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    ax1.set_title("OOF Spearman Rank Correlation (Model Families)")
    fig1.tight_layout()

    # 2. OOF ROC-AUC comparison bar chart
    labels = list(model_aucs.keys())
    values = [model_aucs[k] for k in labels]
    fig2, ax2 = plt.subplots(figsize=(9, 5))
    colors = ["#4c78a8" if "ensemble" not in k and "final" not in k else "#e45756" for k in labels]
    bars = ax2.barh(labels, values, color=colors)
    ax2.axvline(BASELINE_OOF_ROC_AUC, color="gray", linestyle="--", label="ML-01 Baseline (0.758333)")
    min_v = min(values + [BASELINE_OOF_ROC_AUC]) - 0.005
    max_v = max(values) + 0.002
    ax2.set_xlim(min_v, max_v)
    for bar, val in zip(bars, values, strict=True):
        ax2.text(
            val + 0.0002,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.6f}",
            va="center",
            fontsize=8,
        )
    ax2.set_xlabel("OOF ROC-AUC")
    ax2.set_title("OOF ROC-AUC Comparison Across Models & Ensembles")
    ax2.legend(loc="lower right")
    fig2.tight_layout()

    # 3. Final ROC curve & OOF/Test distribution
    fpr, tpr, _ = roc_curve(y_true, final_oof_preds)
    final_auc = roc_auc_score(y_true, final_oof_preds)
    fig3, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, label=f"{champion_label} (AUC={final_auc:.6f})", color="#e45756")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Final Ensemble ROC Curve (OOF)")
    axes[0].legend(loc="lower right")

    axes[1].hist(final_oof_preds, bins=50, density=True, alpha=0.55, label="OOF", color="#4c78a8")
    axes[1].hist(final_test_preds, bins=50, density=True, alpha=0.55, label="Test", color="#f58518")
    axes[1].set_xlabel("Predicted Probability")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Final Ensemble Prediction Distribution")
    axes[1].legend(loc="upper right")
    fig3.tight_layout()

    return {
        "01_model_correlation_heatmap.png": fig1,
        "02_ensemble_oof_auc_comparison.png": fig2,
        "03_final_roc_and_distribution.png": fig3,
    }


def render_ensemble_summary_markdown(payload: dict[str, Any]) -> str:
    """Render a concise Markdown summary of the ensembling and diversity experiment."""
    ind = payload["individual_oof_aucs"]
    gbdt_strats = payload["gbdt_ensemble"]["strategies"]
    lin_exp = payload["linear_experiment"]
    decision = payload["champion_decision"]

    lines = [
        "# Ensemble & Multi-Family Diversity Summary (ML-02 Phase 5)",
        "",
        f"- **Run Name**: `{payload['run_name']}`",
        f"- **Champion**: `{decision['champion_label']}`",
        f"- **Final OOF ROC-AUC**: `{payload['final_oof_roc_auc']:.6f}`",
        f"- **ML-01 Baseline OOF ROC-AUC**: `{BASELINE_OOF_ROC_AUC:.6f}`",
        f"- **Lift vs ML-01 Baseline**: `{payload['lift_vs_ml01_baseline']:+.6f}`",
        "",
        "## 1. Individual Model Family OOF ROC-AUC",
        "",
        "| Model Family | OOF ROC-AUC |",
        "| :--- | ---: |",
        f"| LightGBM (Optuna v2) | {ind['lgbm']:.6f} |",
        f"| CatBoost (Optuna v2) | {ind['catboost']:.6f} |",
        f"| XGBoost (Optuna v2) | {ind['xgb']:.6f} |",
        f"| Linear (LogisticRegression C=0.1) | {ind['linear']:.6f} |",
        "",
        "## 2. Official 3-GBDT Ensemble Strategies (Out-Of-Fold)",
        "",
        "| Strategy | OOF ROC-AUC |",
        "| :--- | ---: |",
        f"| Weighted Probability Blend | {gbdt_strats['weighted_prob_blend']['oof_auc']:.6f} |",
        f"| Weighted Rank Averaging | {gbdt_strats['weighted_rank_avg']['oof_auc']:.6f} |",
        f"| Logistic Regression Stacking (Logits) | {gbdt_strats['logit_stacking']['oof_auc']:.6f} |",
        "",
        (
            f"**Best 3-GBDT Strategy**: `{payload['gbdt_ensemble']['best_strategy']}` "
            f"(`{payload['gbdt_ensemble']['gbdt_ensemble_oof_auc']:.6f}`)"
        ),
        "",
        "## 3. Linear Diversity Experiment (4-Model Stacking)",
        "",
        f"- **4-Model Stacking OOF ROC-AUC**: `{lin_exp['ensemble_4m_oof_auc']:.6f}`",
        f"- **Required Margin**: `+{LINEAR_PROMOTION_MARGIN:.6f}` over 3-GBDT Ensemble",
        f"- **Promoted to Official Champion?**: `{decision['linear_promoted']}`",
        f"- **Status**: {decision['reason']}",
        "",
        "## 4. Submission Validation (`output/submission.csv`)",
        "",
        f"- **Rows × Cols**: `{payload['submission_validation']['rows']} × {payload['submission_validation']['cols']}`",
        f"- **Nulls / NaNs**: `{payload['submission_validation']['null_count']} / {payload['submission_validation']['nan_count']}`",
        f"- **Probability Range**: `[{payload['submission_validation']['min_prob']:.6f}, {payload['submission_validation']['max_prob']:.6f}]`",
    ]
    return "\n".join(lines) + "\n"


def run_ensemble_pipeline(
    run_name: str = "ensemble_v2",
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full Phase 5 ensembling, linear diversity experiment, and MLflow logging."""
    train_v2_path = Path("data/processed/train_fe_v2.parquet")
    test_v2_path = Path("data/processed/test_fe_v2.parquet")
    submission_path = Path("output/submission.csv")
    oof_linear_path = Path("output/oof_linear.parquet")
    test_linear_path = Path("output/test_linear.parquet")
    metrics_json_path = Path("reports/ensemble_metrics.json")
    summary_md_path = Path("reports/ensemble_summary.md")

    gbdt_data = load_and_align_gbdt_predictions("output")
    train_df = pl.read_parquet(train_v2_path)
    test_df = pl.read_parquet(test_v2_path)

    if not np.array_equal(gbdt_data["oof_ids"], train_df["SK_ID_CURR"].to_numpy()):
        raise ValueError("SK_ID_CURR mismatch between GBDT OOF predictions and train_fe_v2.")
    if not np.array_equal(gbdt_data["test_ids"], test_df["SK_ID_CURR"].to_numpy()):
        raise ValueError("SK_ID_CURR mismatch between GBDT test predictions and test_fe_v2.")

    splits = get_cv_splits(
        train_df,
        target_col="TARGET",
        config=CVConfig(strategy="stratified_kfold", n_splits=n_splits, random_state=seed),
    )

    y_true = gbdt_data["y_true"]
    oof_3m = gbdt_data["oof_matrix"]
    test_3m = gbdt_data["test_matrix"]

    lgbm_oof_auc = float(roc_auc_score(y_true, oof_3m[:, 0]))
    catboost_oof_auc = float(roc_auc_score(y_true, oof_3m[:, 1]))
    xgb_oof_auc = float(roc_auc_score(y_true, oof_3m[:, 2]))

    # Official 3-GBDT Ensemble
    gbdt_res = evaluate_gbdt_ensembles(oof_3m, test_3m, y_true, splits)
    gbdt_ensemble_oof_auc = float(gbdt_res["best_oof_auc"])

    # Optional Linear Diversity Experiment
    linear_res = train_linear_oof_cv(train_df, test_df, splits, seed=seed)
    linear_oof_auc = float(linear_res["oof_auc"])

    pl.DataFrame(
        {
            "SK_ID_CURR": gbdt_data["oof_ids"],
            "TARGET": y_true,
            "pred_linear": linear_res["oof_preds"],
        }
    ).write_parquet(oof_linear_path)
    pl.DataFrame(
        {
            "SK_ID_CURR": gbdt_data["test_ids"],
            "pred_linear": linear_res["test_preds"],
        }
    ).write_parquet(test_linear_path)

    oof_4m = np.column_stack([oof_3m, linear_res["oof_preds"]])
    test_4m = np.column_stack([test_3m, linear_res["test_preds"]])
    corr_4m = compute_spearman_correlation_matrix(oof_4m, ["lgbm", "catboost", "xgb", "linear"])

    stack_4m_res = evaluate_4model_stacking(oof_4m, test_4m, y_true, splits)
    ensemble_4m_oof_auc = float(stack_4m_res["oof_auc"])

    # Strict decision rule
    linear_promoted = ensemble_4m_oof_auc > (gbdt_ensemble_oof_auc + LINEAR_PROMOTION_MARGIN)
    if linear_promoted:
        champion_label = "4-Model Stacking (3 GBDTs + Linear)"
        final_oof_preds = stack_4m_res["oof_preds"]
        final_test_preds = stack_4m_res["test_preds"]
        final_oof_roc_auc = ensemble_4m_oof_auc
        decision_reason = (
            f"4-model stacking ({ensemble_4m_oof_auc:.6f}) exceeded 3-GBDT ensemble "
            f"({gbdt_ensemble_oof_auc:.6f}) by more than {LINEAR_PROMOTION_MARGIN:.6f}; promoted."
        )
    else:
        champion_label = f"Official 3-GBDT Ensemble ({gbdt_res['best_strategy']})"
        final_oof_preds = gbdt_res["best_oof_preds"]
        final_test_preds = gbdt_res["best_test_preds"]
        final_oof_roc_auc = gbdt_ensemble_oof_auc
        decision_reason = (
            f"4-model stacking ({ensemble_4m_oof_auc:.6f}) did not exceed 3-GBDT ensemble "
            f"({gbdt_ensemble_oof_auc:.6f}) by > {LINEAR_PROMOTION_MARGIN:.6f}; "
            "linear experiment documented as non-official (discarded)."
        )

    lift_vs_ml01 = float(final_oof_roc_auc - BASELINE_OOF_ROC_AUC)

    # Write & validate official submission.csv
    submission_df = pl.DataFrame(
        {
            "SK_ID_CURR": gbdt_data["test_ids"],
            "TARGET": np.clip(final_test_preds, 1e-6, 1.0 - 1e-6),
        }
    )
    submission_df.write_csv(submission_path)
    submission_val = validate_submission_against_sample(submission_path)

    payload: dict[str, Any] = {
        "run_name": run_name,
        "seed": seed,
        "n_splits": n_splits,
        "baseline_oof_roc_auc": BASELINE_OOF_ROC_AUC,
        "individual_oof_aucs": {
            "lgbm": lgbm_oof_auc,
            "catboost": catboost_oof_auc,
            "xgb": xgb_oof_auc,
            "linear": linear_oof_auc,
        },
        "spearman_correlation_matrix": corr_4m,
        "gbdt_ensemble": {
            "best_strategy": gbdt_res["best_strategy"],
            "gbdt_ensemble_oof_auc": gbdt_ensemble_oof_auc,
            "strategies": {
                k: {
                    "oof_auc": float(v["oof_auc"]),
                    **{k2: v[k2] for k2 in ("mean_weights", "mean_coefs") if k2 in v},
                }
                for k, v in gbdt_res["strategies"].items()
            },
        },
        "linear_experiment": {
            "status": "promoted" if linear_promoted else "discarded_non_official",
            "n_numeric_features": linear_res["n_numeric_features"],
            "linear_oof_auc": linear_oof_auc,
            "linear_fold_aucs": linear_res["fold_aucs"],
            "ensemble_4m_oof_auc": ensemble_4m_oof_auc,
            "ensemble_4m_mean_coefs": stack_4m_res["mean_coefs"],
            "promotion_margin": LINEAR_PROMOTION_MARGIN,
        },
        "champion_decision": {
            "champion_label": champion_label,
            "linear_promoted": linear_promoted,
            "reason": decision_reason,
        },
        "final_oof_roc_auc": final_oof_roc_auc,
        "lift_vs_ml01_baseline": lift_vs_ml01,
        "submission_validation": submission_val,
        "outputs": {
            "submission_csv": str(submission_path),
            "oof_linear_parquet": str(oof_linear_path),
            "test_linear_parquet": str(test_linear_path),
        },
    }

    with init_mlflow_run(run_name=run_name, tags={"phase": "5_ensemble", "pipeline": "ml02"}):
        log_dataset_version(train_df, train_v2_path, "train_fe_v2")
        log_dataset_version(test_df, test_v2_path, "test_fe_v2")

        mlflow.log_params(
            {
                "gbdt_best_strategy": gbdt_res["best_strategy"],
                "linear_promoted": linear_promoted,
                "champion_label": champion_label,
                "n_splits": n_splits,
                "seed": seed,
            }
        )
        mlflow.log_metrics(
            {
                "lgbm_oof_auc": lgbm_oof_auc,
                "catboost_oof_auc": catboost_oof_auc,
                "xgb_oof_auc": xgb_oof_auc,
                "linear_oof_auc": linear_oof_auc,
                "gbdt_ensemble_oof_auc": gbdt_ensemble_oof_auc,
                "ensemble_4m_oof_auc": ensemble_4m_oof_auc,
                "final_oof_roc_auc": final_oof_roc_auc,
                "lift_vs_ml01_baseline": lift_vs_ml01,
            }
        )

        model_auc_chart = {
            "lgbm_optuna": lgbm_oof_auc,
            "catboost_optuna": catboost_oof_auc,
            "xgb_optuna": xgb_oof_auc,
            "linear_logreg": linear_oof_auc,
            "gbdt_blend": gbdt_res["strategies"]["weighted_prob_blend"]["oof_auc"],
            "gbdt_rank_avg": gbdt_res["strategies"]["weighted_rank_avg"]["oof_auc"],
            "gbdt_logit_stack": gbdt_res["strategies"]["logit_stacking"]["oof_auc"],
            "ensemble_4m_stack": ensemble_4m_oof_auc,
            "final_champion": final_oof_roc_auc,
        }
        figures = build_ensemble_diagnostic_figures(
            model_names=["lgbm", "catboost", "xgb", "linear"],
            corr_matrix=corr_4m,
            model_aucs=model_auc_chart,
            y_true=y_true,
            final_oof_preds=final_oof_preds,
            final_test_preds=final_test_preds,
            champion_label=champion_label,
        )
        log_figures_as_artifacts(figures, artifact_subdir="plots")

        log_existing_file_artifact(submission_path, artifact_subdir="submission")
        write_and_log_artifact(
            content=json.dumps(payload, indent=2),
            output_path=metrics_json_path,
            artifact_subdir="reports",
        )
        write_and_log_artifact(
            content=render_ensemble_summary_markdown(payload),
            output_path=summary_md_path,
            artifact_subdir="reports",
        )

    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Phase 5 ensembling."""
    parser = argparse.ArgumentParser(
        description="Run multi-family ensembling, linear diversity experiment, and submission."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="ensemble_v2",
        help="MLflow run name (default: ensemble_v2).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of CV splits (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for Phase 5 ensembling."""
    args = parse_args(argv)
    payload = run_ensemble_pipeline(
        run_name=args.run_name,
        n_splits=args.n_splits,
        seed=args.seed,
    )
    print(
        f"Ensemble completed: champion={payload['champion_decision']['champion_label']} | "
        f"final_oof_roc_auc={payload['final_oof_roc_auc']:.6f} | "
        f"lift_vs_ml01={payload['lift_vs_ml01_baseline']:+.6f}"
    )


if __name__ == "__main__":
    main()
