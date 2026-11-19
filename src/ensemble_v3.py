"""Phase 5 v3: Expert Meta-Stacking (M0 vs M1 vs M2) & Isolated MLP Gate."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import matplotlib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.models.train_regime_experts import (
    get_bureau_missing_ge_2_mask,
    get_employment_anom_mask,
)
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

ML02_BENCHMARK_OOF_ROC_AUC = 0.762740
ML03_BENCHMARK_OOF_ROC_AUC = 0.763894
MLP_PROMOTION_MARGIN = 0.00005

MODEL_SPECS: list[tuple[str, str, str, str]] = [
    ("lgbm", "oof_lgbm_optuna.parquet", "test_lgbm_optuna.parquet", "pred_lgbm"),
    ("catboost", "oof_catboost_optuna.parquet", "test_catboost_optuna.parquet", "pred_catboost"),
    ("xgb", "oof_xgb_optuna.parquet", "test_xgb_optuna.parquet", "pred_xgb"),
    ("no_ext", "oof_no_ext_expert.parquet", "test_no_ext_expert.parquet", "pred_no_ext"),
    (
        "regime_employed",
        "oof_regime_experts.parquet",
        "test_regime_experts.parquet",
        "pred_regime_employed",
    ),
    (
        "regime_bureau",
        "oof_regime_experts.parquet",
        "test_regime_experts.parquet",
        "pred_regime_bureau",
    ),
    ("mlp", "oof_mlp.parquet", "test_mlp.parquet", "pred_mlp"),
]


def get_model_specs(use_v3_gbdt: bool = False) -> list[tuple[str, str, str, str]]:
    """Return model OOF/test file specs, optionally using v3 GBDT predictions."""
    if not use_v3_gbdt:
        return list(MODEL_SPECS)
    gbdt_v3 = [
        ("lgbm", "oof_lgbm_v3.parquet", "test_lgbm_v3.parquet", "pred_lgbm"),
        ("catboost", "oof_catboost_v3.parquet", "test_catboost_v3.parquet", "pred_catboost"),
        ("xgb", "oof_xgb_v3.parquet", "test_xgb_v3.parquet", "pred_xgb"),
    ]
    return gbdt_v3 + list(MODEL_SPECS[3:])


def load_and_align_v3_predictions(
    output_dir: str | Path = "output",
    use_v3_gbdt: bool = False,
) -> dict[str, Any]:
    """Load OOF and test predictions for all 7 models in Polars and validate SK_ID_CURR."""
    out_path = Path(output_dir)
    specs = get_model_specs(use_v3_gbdt=use_v3_gbdt)
    oof_cache: dict[str, pl.DataFrame] = {}
    test_cache: dict[str, pl.DataFrame] = {}

    for _, oof_file, test_file, _ in specs:
        if oof_file not in oof_cache:
            oof_cache[oof_file] = pl.read_parquet(out_path / oof_file)
        if test_file not in test_cache:
            test_cache[test_file] = pl.read_parquet(out_path / test_file)

    ref_oof = oof_cache[specs[0][1]]
    ref_test = test_cache[specs[0][2]]
    ref_oof_ids = ref_oof["SK_ID_CURR"].to_numpy()
    ref_target = ref_oof["TARGET"].to_numpy().astype(np.int32)
    ref_test_ids = ref_test["SK_ID_CURR"].to_numpy()

    oof_cols: list[np.ndarray] = []
    test_cols: list[np.ndarray] = []
    model_names: list[str] = []

    for name, oof_file, test_file, pred_col in specs:
        oof_df = oof_cache[oof_file]
        test_df = test_cache[test_file]

        for required in ("SK_ID_CURR", "TARGET", pred_col):
            if required not in oof_df.columns:
                raise ValueError(f"OOF file {oof_file} missing column '{required}'.")
        for required in ("SK_ID_CURR", pred_col):
            if required not in test_df.columns:
                raise ValueError(f"Test file {test_file} missing column '{required}'.")

        if not np.array_equal(ref_oof_ids, oof_df["SK_ID_CURR"].to_numpy()):
            raise ValueError(f"OOF SK_ID_CURR mismatch in {oof_file} ({name}).")
        if not np.array_equal(ref_target, oof_df["TARGET"].to_numpy().astype(np.int32)):
            raise ValueError(f"OOF TARGET mismatch in {oof_file} ({name}).")
        if not np.array_equal(ref_test_ids, test_df["SK_ID_CURR"].to_numpy()):
            raise ValueError(f"Test SK_ID_CURR mismatch in {test_file} ({name}).")

        oof_vals = oof_df[pred_col].to_numpy().astype(np.float64)
        test_vals = test_df[pred_col].to_numpy().astype(np.float64)
        if not (np.all(np.isfinite(oof_vals)) and np.all(np.isfinite(test_vals))):
            raise ValueError(f"Non-finite predictions detected for {name}.")

        model_names.append(name)
        oof_cols.append(oof_vals)
        test_cols.append(test_vals)

    return {
        "model_names": model_names,
        "oof_ids": ref_oof_ids,
        "y_true": ref_target,
        "test_ids": ref_test_ids,
        "oof_matrix": np.column_stack(oof_cols),
        "test_matrix": np.column_stack(test_cols),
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

    return {
        name_i: {name_j: float(corr_arr[i, j]) for j, name_j in enumerate(model_names)}
        for i, name_i in enumerate(model_names)
    }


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
        return float(-roc_auc_score(y_train, p_train @ w))

    result = minimize(
        objective,
        x0=init_logits,
        method="Powell",
        options={"maxiter": 500, "ftol": 1e-6},
    )
    return _softmax(result.x)


def evaluate_weighted_rank_avg_oof(
    oof_matrix: np.ndarray,
    test_matrix: np.ndarray,
    y_true: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Evaluate Weighted Rank Averaging strictly Out-Of-Fold."""
    n_train = oof_matrix.shape[0]
    n_test = test_matrix.shape[0]
    n_folds = len(splits)

    rank_oof = np.zeros(n_train, dtype=np.float64)
    rank_test_folds = np.zeros((n_folds, n_test), dtype=np.float64)
    weights_list: list[list[float]] = []
    test_ranks = _to_normalized_ranks(test_matrix)

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        tr_ranks = _to_normalized_ranks(oof_matrix[tr_idx])
        val_ranks = _to_normalized_ranks(oof_matrix[val_idx])
        w_rank = _fit_simplex_auc_weights(tr_ranks, y_true[tr_idx])
        weights_list.append([float(x) for x in w_rank])
        rank_oof[val_idx] = val_ranks @ w_rank
        rank_test_folds[fold_idx] = test_ranks @ w_rank

    return {
        "oof_preds": rank_oof,
        "test_preds": np.mean(rank_test_folds, axis=0),
        "oof_auc": float(roc_auc_score(y_true, rank_oof)),
        "mean_weights": [float(x) for x in np.mean(weights_list, axis=0)],
    }


def evaluate_logit_stacking_oof(
    oof_matrix: np.ndarray,
    test_matrix: np.ndarray,
    y_true: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    c_reg: float = 1.0,
) -> dict[str, Any]:
    """Evaluate LogisticRegression stacking on clipped logits strictly Out-Of-Fold."""
    oof_logits = _to_logits(oof_matrix)
    test_logits = _to_logits(test_matrix)

    stack_oof = np.zeros(oof_matrix.shape[0], dtype=np.float64)
    stack_test_folds = np.zeros((len(splits), test_matrix.shape[0]), dtype=np.float64)
    coefs_list: list[list[float]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        meta_clf = LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs")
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


def evaluate_conditional_regime_blending_oof(
    oof_matrix: np.ndarray,
    test_matrix: np.ndarray,
    y_true: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    train_emp_anom: np.ndarray,
    train_ext_miss: np.ndarray,
    test_emp_anom: np.ndarray,
    test_ext_miss: np.ndarray,
    c_reg: float = 1.0,
) -> dict[str, Any]:
    """Evaluate regime-conditional LogisticRegression logit blending strictly OOF."""
    oof_logits = _to_logits(oof_matrix)
    test_logits = _to_logits(test_matrix)

    train_regime_id = train_emp_anom.astype(np.int32) * 2 + train_ext_miss.astype(np.int32)
    test_regime_id = test_emp_anom.astype(np.int32) * 2 + test_ext_miss.astype(np.int32)

    regime_labels = {
        0: "emp_anom_0__ext_miss_lt2",
        1: "emp_anom_0__ext_miss_ge2",
        2: "emp_anom_1__ext_miss_lt2",
        3: "emp_anom_1__ext_miss_ge2",
    }

    cond_oof = np.zeros(oof_matrix.shape[0], dtype=np.float64)
    cond_test_folds = np.zeros((len(splits), test_matrix.shape[0]), dtype=np.float64)
    regime_coefs: dict[int, list[list[float]]] = {rid: [] for rid in regime_labels}

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        global_clf = LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs")
        global_clf.fit(oof_logits[tr_idx], y_true[tr_idx])

        tr_reg = train_regime_id[tr_idx]
        val_reg = train_regime_id[val_idx]

        for rid in regime_labels:
            tr_mask = tr_reg == rid
            val_mask = val_reg == rid
            test_mask = test_regime_id == rid

            y_tr_reg = y_true[tr_idx][tr_mask]
            if int(np.sum(tr_mask)) >= 20 and np.unique(y_tr_reg).size >= 2:
                clf = LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs")
                clf.fit(oof_logits[tr_idx][tr_mask], y_tr_reg)
            else:
                clf = global_clf

            regime_coefs[rid].append([float(x) for x in clf.coef_[0]])

            if np.any(val_mask):
                cond_oof[val_idx[val_mask]] = clf.predict_proba(oof_logits[val_idx][val_mask])[:, 1]
            if np.any(test_mask):
                cond_test_folds[fold_idx, test_mask] = clf.predict_proba(test_logits[test_mask])[:, 1]

    mean_regime_coefs = {
        regime_labels[rid]: [float(x) for x in np.mean(coefs, axis=0)]
        for rid, coefs in regime_coefs.items()
    }
    return {
        "oof_preds": cond_oof,
        "test_preds": np.mean(cond_test_folds, axis=0),
        "oof_auc": float(roc_auc_score(y_true, cond_oof)),
        "mean_regime_coefs": mean_regime_coefs,
    }


def evaluate_m1_ensembles(
    oof_m1: np.ndarray,
    test_m1: np.ndarray,
    y_true: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    train_emp_anom: np.ndarray,
    train_ext_miss: np.ndarray,
    test_emp_anom: np.ndarray,
    test_ext_miss: np.ndarray,
) -> dict[str, Any]:
    """Evaluate all 3 M1 strategies (6 signals: 3 GBDTs + No-EXT + 2 Regime Experts)."""
    strategies = {
        "weighted_rank_avg": evaluate_weighted_rank_avg_oof(oof_m1, test_m1, y_true, splits),
        "logit_stacking": evaluate_logit_stacking_oof(oof_m1, test_m1, y_true, splits),
        "conditional_regime_blending": evaluate_conditional_regime_blending_oof(
            oof_m1,
            test_m1,
            y_true,
            splits,
            train_emp_anom=train_emp_anom,
            train_ext_miss=train_ext_miss,
            test_emp_anom=test_emp_anom,
            test_ext_miss=test_ext_miss,
        ),
    }
    best_strategy = max(strategies, key=lambda k: strategies[k]["oof_auc"])
    return {
        "strategies": strategies,
        "best_strategy": best_strategy,
        "best_oof_auc": float(strategies[best_strategy]["oof_auc"]),
        "best_oof_preds": strategies[best_strategy]["oof_preds"],
        "best_test_preds": strategies[best_strategy]["test_preds"],
    }


def evaluate_m2_with_mlp(
    oof_m2: np.ndarray,
    test_m2: np.ndarray,
    y_true: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    m1_best_strategy: str,
    train_emp_anom: np.ndarray,
    train_ext_miss: np.ndarray,
    test_emp_anom: np.ndarray,
    test_ext_miss: np.ndarray,
) -> dict[str, Any]:
    """Evaluate adding isolated MLP predictions on top of the M1 winning strategy."""
    if m1_best_strategy == "weighted_rank_avg":
        return evaluate_weighted_rank_avg_oof(oof_m2, test_m2, y_true, splits)
    if m1_best_strategy == "logit_stacking":
        return evaluate_logit_stacking_oof(oof_m2, test_m2, y_true, splits)
    if m1_best_strategy == "conditional_regime_blending":
        return evaluate_conditional_regime_blending_oof(
            oof_m2,
            test_m2,
            y_true,
            splits,
            train_emp_anom=train_emp_anom,
            train_ext_miss=train_ext_miss,
            test_emp_anom=test_emp_anom,
            test_ext_miss=test_ext_miss,
        )
    raise ValueError(f"Unsupported M1 strategy: {m1_best_strategy}")


def compute_regime_slice_aucs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    emp_anom_mask: np.ndarray,
    ext_miss_mask: np.ndarray,
) -> dict[str, float]:
    """Compute ROC-AUC across global and regime slices."""
    slices = {
        "global": np.ones_like(y_true, dtype=bool),
        "days_employed_anom_1": emp_anom_mask,
        "days_employed_anom_0": ~emp_anom_mask,
        "ext_missing_ge_2": ext_miss_mask,
        "ext_missing_lt_2": ~ext_miss_mask,
    }
    results: dict[str, float] = {}
    for name, mask in slices.items():
        if int(np.sum(mask)) > 0 and np.unique(y_true[mask]).size >= 2:
            results[name] = float(roc_auc_score(y_true[mask], y_pred[mask]))
    return results


def build_v3_diagnostic_figures(
    model_names: list[str],
    corr_matrix: dict[str, dict[str, float]],
    stage_aucs: dict[str, float],
    slice_comparison: dict[str, dict[str, float]],
) -> dict[str, plt.Figure]:
    """Build 2 diagnostic Matplotlib figures for MLflow logging (no loose PNGs)."""
    # Figure 1: Spearman correlation heatmap + OOF ROC-AUC lift comparison
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    corr_arr = np.array([[corr_matrix[r][c] for c in model_names] for r in model_names])
    im = ax1.imshow(corr_arr, vmin=0.75, vmax=1.0, cmap="YlGnBu")
    ax1.set_xticks(range(len(model_names)))
    ax1.set_yticks(range(len(model_names)))
    ax1.set_xticklabels(model_names, rotation=35, ha="right", fontsize=8)
    ax1.set_yticklabels(model_names, fontsize=8)
    for i in range(len(model_names)):
        for j in range(len(model_names)):
            ax1.text(
                j,
                i,
                f"{corr_arr[i, j]:.3f}",
                ha="center",
                va="center",
                color="black" if corr_arr[i, j] < 0.90 else "white",
                fontsize=7.5,
            )
    fig1.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    ax1.set_title("OOF Spearman Correlation (GBDTs + Experts + MLP)")

    labels = list(stage_aucs.keys())
    values = [stage_aucs[k] for k in labels]
    colors = [
        "#e45756" if ("M0" in k or "M1" in k or "M2" in k or "Final" in k) else "#4c78a8"
        for k in labels
    ]
    bars = ax2.barh(labels, values, color=colors)
    ax2.axvline(
        ML02_BENCHMARK_OOF_ROC_AUC,
        color="gray",
        linestyle="--",
        label=f"ML-02 Benchmark ({ML02_BENCHMARK_OOF_ROC_AUC:.6f})",
    )
    min_v = min(values + [ML02_BENCHMARK_OOF_ROC_AUC]) - 0.005
    max_v = max(values) + 0.003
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
    ax2.set_title("Progressive OOF ROC-AUC Lift (M0 vs M1 vs M2)")
    ax2.legend(loc="lower right", fontsize=8)
    fig1.tight_layout()

    # Figure 2: Regime slice comparison (M0 vs M1 vs M2)
    slice_names = list(slice_comparison["M0"].keys())
    stage_keys = ["M0", "M1", "M2"]
    x = np.arange(len(slice_names))
    width = 0.25
    fig2, ax = plt.subplots(figsize=(11, 5.5))
    palette = {"M0": "#4c78a8", "M1": "#54a24b", "M2": "#f58518"}
    for idx, st in enumerate(stage_keys):
        vals = [slice_comparison[st][s] for s in slice_names]
        offset = (idx - 1) * width
        rects = ax.bar(x + offset, vals, width, label=st, color=palette[st])
        for rect, val in zip(rects, vals, strict=True):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                val + 0.0008,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=0,
            )

    all_slice_vals = [slice_comparison[st][s] for st in stage_keys for s in slice_names]
    ax.set_ylim(min(all_slice_vals) - 0.01, max(all_slice_vals) + 0.01)
    ax.set_xticks(x)
    ax.set_xticklabels(slice_names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("OOF ROC-AUC")
    ax.set_title("Regime Slice ROC-AUC Comparison: M0 vs M1 vs M2")
    ax.legend(loc="lower right")
    fig2.tight_layout()

    return {
        "01_v3_correlation_and_auc_lift.png": fig1,
        "02_v3_regime_slice_comparison.png": fig2,
    }


def render_v3_summary_markdown(payload: dict[str, Any]) -> str:
    """Render Markdown summary of Phase 5 v3 progressive ensembling."""
    ind = payload["individual_oof_aucs"]
    m0 = payload["progressive_comparison"]["M0_ml02_benchmark"]
    m1 = payload["progressive_comparison"]["M1_gbdt_plus_experts"]
    m2 = payload["progressive_comparison"]["M2_plus_mlp_isolated"]
    decision = payload["champion_decision"]

    gbdt_tag = "v3" if payload.get("use_v3_gbdt") else "Optuna v2"
    lines = [
        "# Ensemble v3 Summary: Expert Meta-Stacking & Isolated MLP Gate",
        "",
        f"- **Run Name**: `{payload['run_name']}`",
        f"- **Use v3 GBDTs**: `{payload.get('use_v3_gbdt', False)}`",
        f"- **Champion**: `{decision['champion_label']}` (`{decision['champion_stage']}`)",
        f"- **Final OOF ROC-AUC**: `{payload['final_oof_roc_auc']:.6f}`",
        f"- **ML-02 Benchmark (`M0`)**: `{m0['oof_auc']:.6f}` (ref: `{ML02_BENCHMARK_OOF_ROC_AUC:.6f}`)",
        f"- **Lift vs ML-02 Benchmark**: `{payload['lift_vs_ml02_benchmark']:+.6f}`",
        f"- **ML-03 Benchmark**: `{ML03_BENCHMARK_OOF_ROC_AUC:.6f}`",
        f"- **Lift vs ML-03 Benchmark**: `{payload.get('lift_vs_ml03_benchmark', payload['final_oof_roc_auc'] - ML03_BENCHMARK_OOF_ROC_AUC):+.6f}`",
        f"- **Submission Updated (`output/submission.csv`)**: `{payload['submission_updated']}`",
        "",
        "## 1. Individual Model & Expert OOF ROC-AUC",
        "",
        "| Model / Expert | OOF ROC-AUC |",
        "| :--- | ---: |",
        f"| LightGBM ({gbdt_tag}) | {ind['lgbm']:.6f} |",
        f"| CatBoost ({gbdt_tag}) | {ind['catboost']:.6f} |",
        f"| XGBoost ({gbdt_tag}) | {ind['xgb']:.6f} |",
        f"| No-EXT Expert (v3) | {ind['no_ext']:.6f} |",
        f"| Regime Expert: Employed Anom (v3) | {ind['regime_employed']:.6f} |",
        f"| Regime Expert: Bureau Missing (v3) | {ind['regime_bureau']:.6f} |",
        f"| MLPClassifier Isolated (v3) | {ind['mlp']:.6f} |",
        "",
        "## 2. Progressive Evaluation (M0 vs M1 vs M2, 5-Fold OOF)",
        "",
        "| Stage / Strategy | OOF ROC-AUC | Delta vs M0 |",
        "| :--- | ---: | ---: |",
        f"| **M0**: 3-GBDT Weighted Rank Avg | {m0['oof_auc']:.6f} | +0.000000 |",
        f"| **M1**: Weighted Rank Avg (6 signals) | {m1['strategies']['weighted_rank_avg']['oof_auc']:.6f} | {m1['strategies']['weighted_rank_avg']['oof_auc'] - m0['oof_auc']:+.6f} |",
        f"| **M1**: Logit Stacking (6 signals) | {m1['strategies']['logit_stacking']['oof_auc']:.6f} | {m1['strategies']['logit_stacking']['oof_auc'] - m0['oof_auc']:+.6f} |",
        f"| **M1**: Conditional Regime Blending (6 signals) | {m1['strategies']['conditional_regime_blending']['oof_auc']:.6f} | {m1['strategies']['conditional_regime_blending']['oof_auc'] - m0['oof_auc']:+.6f} |",
        f"| **M1 Winner** (`{m1['best_strategy']}`) | **{m1['base_experts_oof_auc']:.6f}** | **{m1['base_experts_oof_auc'] - m0['oof_auc']:+.6f}** |",
        f"| **M2**: M1 Winner + Isolated MLP (`{m2['strategy']}`) | {m2['mlp_stack_oof_auc']:.6f} | {m2['mlp_stack_oof_auc'] - m0['oof_auc']:+.6f} |",
        "",
        "## 3. Isolated MLP Gate Decision",
        "",
        f"- **M1 Base Experts OOF AUC**: `{m1['base_experts_oof_auc']:.6f}`",
        f"- **M2 (+ MLP) OOF AUC**: `{m2['mlp_stack_oof_auc']:.6f}`",
        f"- **Required Margin**: `+{MLP_PROMOTION_MARGIN:.6f}`",
        f"- **MLP Promoted?**: `{m2['mlp_promoted']}` (`{m2['status']}`)",
        f"- **Reason**: {decision['reason']}",
        "",
        "## 4. Regime Slice Comparison (OOF ROC-AUC)",
        "",
        "| Slice | M0 | M1 | M2 |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for sl in payload["regime_slice_comparison"]["M0"]:
        s_m0 = payload["regime_slice_comparison"]["M0"][sl]
        s_m1 = payload["regime_slice_comparison"]["M1"][sl]
        s_m2 = payload["regime_slice_comparison"]["M2"][sl]
        lines.append(f"| `{sl}` | {s_m0:.6f} | {s_m1:.6f} | {s_m2:.6f} |")

    lines.extend(
        [
            "",
            "## 5. Submission Status",
            "",
            f"- **Submission Updated**: `{payload['submission_updated']}`",
            f"- **Rows × Cols**: `{payload['submission_validation']['rows']} × {payload['submission_validation']['cols']}`",
            f"- **Nulls / NaNs**: `{payload['submission_validation']['null_count']} / {payload['submission_validation']['nan_count']}`",
        ]
    )
    return "\n".join(lines) + "\n"


def run_ensemble_v3_pipeline(
    run_name: str = "ensemble_v3",
    n_splits: int = 5,
    seed: int = 42,
    use_v3_gbdt: bool = False,
) -> dict[str, Any]:
    """Run Phase 5 v3 progressive meta-stacking, MLP gate, and MLflow logging."""
    train_v3_path = Path("data/processed/train_fe_v3.parquet")
    test_v3_path = Path("data/processed/test_fe_v3.parquet")
    submission_path = Path("output/submission.csv")
    metrics_json_path = Path("reports/ensemble_v3_metrics.json")
    summary_md_path = Path("reports/ensemble_v3_summary.md")

    pred_data = load_and_align_v3_predictions("output", use_v3_gbdt=use_v3_gbdt)
    train_meta_cols = ["SK_ID_CURR", "TARGET", "DAYS_EMPLOYED", "EXT_SOURCE_MISSING_COUNT"]
    test_meta_cols = ["SK_ID_CURR", "DAYS_EMPLOYED", "EXT_SOURCE_MISSING_COUNT"]

    train_schema = pl.read_parquet_schema(train_v3_path)
    if "DAYS_EMPLOYED_ANOM" in train_schema:
        train_meta_cols.append("DAYS_EMPLOYED_ANOM")
        test_meta_cols.append("DAYS_EMPLOYED_ANOM")

    train_df = pl.read_parquet(train_v3_path, columns=train_meta_cols)
    test_df = pl.read_parquet(test_v3_path, columns=test_meta_cols)

    if not np.array_equal(pred_data["oof_ids"], train_df["SK_ID_CURR"].to_numpy()):
        raise ValueError("SK_ID_CURR mismatch between OOF predictions and train_fe_v3.")
    if not np.array_equal(pred_data["test_ids"], test_df["SK_ID_CURR"].to_numpy()):
        raise ValueError("SK_ID_CURR mismatch between test predictions and test_fe_v3.")

    splits = get_cv_splits(
        train_df,
        target_col="TARGET",
        config=CVConfig(strategy="stratified_kfold", n_splits=n_splits, random_state=seed),
    )

    y_true = pred_data["y_true"]
    model_names = pred_data["model_names"]
    oof_all = pred_data["oof_matrix"]
    test_all = pred_data["test_matrix"]

    train_emp_anom = get_employment_anom_mask(train_df)
    train_ext_miss = get_bureau_missing_ge_2_mask(train_df)
    test_emp_anom = get_employment_anom_mask(test_df)
    test_ext_miss = get_bureau_missing_ge_2_mask(test_df)

    individual_oof_aucs = {
        name: float(roc_auc_score(y_true, oof_all[:, idx]))
        for idx, name in enumerate(model_names)
    }
    corr_matrix = compute_spearman_correlation_matrix(oof_all, model_names)

    # M0: ML-02 Benchmark (3-GBDT Weighted Rank Avg)
    m0_res = evaluate_weighted_rank_avg_oof(oof_all[:, :3], test_all[:, :3], y_true, splits)
    m0_oof_auc = float(m0_res["oof_auc"])

    # M1: 3 GBDTs + No-EXT + 2 Regime Experts (6 signals)
    m1_res = evaluate_m1_ensembles(
        oof_all[:, :6],
        test_all[:, :6],
        y_true,
        splits,
        train_emp_anom=train_emp_anom,
        train_ext_miss=train_ext_miss,
        test_emp_anom=test_emp_anom,
        test_ext_miss=test_ext_miss,
    )
    base_experts_oof_auc = float(m1_res["best_oof_auc"])

    # M2: Isolated MLPClassifier Gate over M1 winner
    m2_res = evaluate_m2_with_mlp(
        oof_all,
        test_all,
        y_true,
        splits,
        m1_best_strategy=m1_res["best_strategy"],
        train_emp_anom=train_emp_anom,
        train_ext_miss=train_ext_miss,
        test_emp_anom=test_emp_anom,
        test_ext_miss=test_ext_miss,
    )
    mlp_stack_oof_auc = float(m2_res["oof_auc"])

    mlp_promoted = mlp_stack_oof_auc > (base_experts_oof_auc + MLP_PROMOTION_MARGIN)
    if mlp_promoted:
        champion_stage = "M2"
        champion_label = f"M2 Meta-Ensemble ({m1_res['best_strategy']} + MLP)"
        final_test_preds = m2_res["test_preds"]
        final_oof_roc_auc = mlp_stack_oof_auc
        decision_reason = (
            f"M2 (+MLP) OOF AUC ({mlp_stack_oof_auc:.6f}) exceeded M1 "
            f"({base_experts_oof_auc:.6f}) by > {MLP_PROMOTION_MARGIN:.6f}; MLP promoted."
        )
    else:
        champion_stage = "M1"
        champion_label = f"M1 Expert Meta-Ensemble ({m1_res['best_strategy']})"
        final_test_preds = m1_res["best_test_preds"]
        final_oof_roc_auc = base_experts_oof_auc
        decision_reason = (
            f"M2 (+MLP) OOF AUC ({mlp_stack_oof_auc:.6f}) did not exceed M1 "
            f"({base_experts_oof_auc:.6f}) by > {MLP_PROMOTION_MARGIN:.6f}; "
            "MLP discarded as non-official experiment."
        )

    target_benchmark = ML03_BENCHMARK_OOF_ROC_AUC if use_v3_gbdt else ML02_BENCHMARK_OOF_ROC_AUC
    submission_updated = final_oof_roc_auc > target_benchmark
    if submission_updated:
        pl.DataFrame(
            {
                "SK_ID_CURR": pred_data["test_ids"],
                "TARGET": np.clip(final_test_preds, 1e-6, 1.0 - 1e-6),
            }
        ).write_csv(submission_path)

    submission_val = validate_submission_against_sample(submission_path)

    slice_comparison = {
        "M0": compute_regime_slice_aucs(y_true, m0_res["oof_preds"], train_emp_anom, train_ext_miss),
        "M1": compute_regime_slice_aucs(
            y_true, m1_res["best_oof_preds"], train_emp_anom, train_ext_miss
        ),
        "M2": compute_regime_slice_aucs(y_true, m2_res["oof_preds"], train_emp_anom, train_ext_miss),
    }

    m1_strategies_summary = {
        k: {
            "oof_auc": float(v["oof_auc"]),
            **{
                k2: v[k2]
                for k2 in ("mean_weights", "mean_coefs", "mean_regime_coefs")
                if k2 in v
            },
        }
        for k, v in m1_res["strategies"].items()
    }

    payload: dict[str, Any] = {
        "run_name": run_name,
        "use_v3_gbdt": use_v3_gbdt,
        "seed": seed,
        "n_splits": n_splits,
        "ml02_benchmark_oof_roc_auc": ML02_BENCHMARK_OOF_ROC_AUC,
        "ml03_benchmark_oof_roc_auc": ML03_BENCHMARK_OOF_ROC_AUC,
        "target_benchmark_oof_roc_auc": target_benchmark,
        "individual_oof_aucs": individual_oof_aucs,
        "spearman_correlation_matrix": corr_matrix,
        "progressive_comparison": {
            "M0_ml02_benchmark": {
                "strategy": "weighted_rank_avg_3gbdt",
                "oof_auc": m0_oof_auc,
                "mean_weights": m0_res["mean_weights"],
            },
            "M1_gbdt_plus_experts": {
                "best_strategy": m1_res["best_strategy"],
                "base_experts_oof_auc": base_experts_oof_auc,
                "lift_vs_m0": float(base_experts_oof_auc - m0_oof_auc),
                "strategies": m1_strategies_summary,
            },
            "M2_plus_mlp_isolated": {
                "strategy": m1_res["best_strategy"],
                "mlp_stack_oof_auc": mlp_stack_oof_auc,
                "delta_vs_m1": float(mlp_stack_oof_auc - base_experts_oof_auc),
                "promotion_margin": MLP_PROMOTION_MARGIN,
                "mlp_promoted": mlp_promoted,
                "status": "promoted" if mlp_promoted else "discarded_non_official",
            },
        },
        "regime_slice_comparison": slice_comparison,
        "champion_decision": {
            "champion_stage": champion_stage,
            "champion_label": champion_label,
            "mlp_promoted": mlp_promoted,
            "reason": decision_reason,
        },
        "final_oof_roc_auc": final_oof_roc_auc,
        "lift_vs_ml02_benchmark": float(final_oof_roc_auc - ML02_BENCHMARK_OOF_ROC_AUC),
        "lift_vs_ml03_benchmark": float(final_oof_roc_auc - ML03_BENCHMARK_OOF_ROC_AUC),
        "submission_updated": submission_updated,
        "submission_validation": submission_val,
    }

    pipeline_tag = "ml04" if use_v3_gbdt else "ml03"
    with init_mlflow_run(run_name=run_name, tags={"phase": "5_ensemble_v3", "pipeline": pipeline_tag}):
        log_dataset_version(train_df, train_v3_path, "train_fe_v3_meta")
        log_dataset_version(test_df, test_v3_path, "test_fe_v3_meta")

        mlflow.log_params(
            {
                "seed": seed,
                "n_splits": n_splits,
                "use_v3_gbdt": use_v3_gbdt,
                "m1_best_strategy": m1_res["best_strategy"],
                "mlp_promoted": mlp_promoted,
                "champion_stage": champion_stage,
                "champion_label": champion_label,
                "submission_updated": submission_updated,
            }
        )

        metrics_to_log: dict[str, float] = {
            f"ind_{k}_oof_auc": v for k, v in individual_oof_aucs.items()
        }
        metrics_to_log.update(
            {
                "m0_oof_auc": m0_oof_auc,
                "m1_weighted_rank_avg_oof_auc": float(
                    m1_res["strategies"]["weighted_rank_avg"]["oof_auc"]
                ),
                "m1_logit_stacking_oof_auc": float(
                    m1_res["strategies"]["logit_stacking"]["oof_auc"]
                ),
                "m1_conditional_regime_blending_oof_auc": float(
                    m1_res["strategies"]["conditional_regime_blending"]["oof_auc"]
                ),
                "base_experts_oof_auc": base_experts_oof_auc,
                "mlp_stack_oof_auc": mlp_stack_oof_auc,
                "final_oof_roc_auc": final_oof_roc_auc,
                "lift_vs_ml02_benchmark": float(final_oof_roc_auc - ML02_BENCHMARK_OOF_ROC_AUC),
                "lift_vs_ml03_benchmark": float(final_oof_roc_auc - ML03_BENCHMARK_OOF_ROC_AUC),
            }
        )
        for st_name, sl_dict in slice_comparison.items():
            for sl_name, sl_val in sl_dict.items():
                metrics_to_log[f"slice_{st_name}_{sl_name}_auc"] = sl_val
        mlflow.log_metrics(metrics_to_log)

        gbdt_suffix = "v3" if use_v3_gbdt else "optuna"
        stage_aucs = {
            f"lgbm_{gbdt_suffix}": individual_oof_aucs["lgbm"],
            f"catboost_{gbdt_suffix}": individual_oof_aucs["catboost"],
            f"xgb_{gbdt_suffix}": individual_oof_aucs["xgb"],
            "regime_employed": individual_oof_aucs["regime_employed"],
            "regime_bureau": individual_oof_aucs["regime_bureau"],
            "mlp_isolated": individual_oof_aucs["mlp"],
            "M0_3gbdt_rank": m0_oof_auc,
            "M1_rank_avg": float(m1_res["strategies"]["weighted_rank_avg"]["oof_auc"]),
            "M1_logit_stack": float(m1_res["strategies"]["logit_stacking"]["oof_auc"]),
            "M1_cond_regime": float(
                m1_res["strategies"]["conditional_regime_blending"]["oof_auc"]
            ),
            "M2_plus_mlp": mlp_stack_oof_auc,
            "Final_Champion": final_oof_roc_auc,
        }
        figures = build_v3_diagnostic_figures(
            model_names=model_names,
            corr_matrix=corr_matrix,
            stage_aucs=stage_aucs,
            slice_comparison=slice_comparison,
        )
        log_figures_as_artifacts(figures, artifact_subdir="plots")

        if submission_updated:
            log_existing_file_artifact(submission_path, artifact_subdir="submission")

        write_and_log_artifact(
            content=json.dumps(payload, indent=2),
            output_path=metrics_json_path,
            artifact_subdir="reports",
        )
        write_and_log_artifact(
            content=render_v3_summary_markdown(payload),
            output_path=summary_md_path,
            artifact_subdir="reports",
        )

    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Phase 5 v3 ensembling."""
    parser = argparse.ArgumentParser(
        description="Run Phase 5 v3 Expert Meta-Stacking & Isolated MLP Gate."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="ensemble_v3",
        help="MLflow run name (default: ensemble_v3).",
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
    parser.add_argument(
        "--use-v3-gbdt",
        action="store_true",
        help="Use v3 GBDT predictions (*_v3.parquet) instead of Optuna v2 (*_optuna.parquet).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for Phase 5 v3 ensembling."""
    args = parse_args(argv)
    payload = run_ensemble_v3_pipeline(
        run_name=args.run_name,
        n_splits=args.n_splits,
        seed=args.seed,
        use_v3_gbdt=args.use_v3_gbdt,
    )
    print(
        f"Ensemble v3 completed: champion={payload['champion_decision']['champion_label']} | "
        f"final_oof_roc_auc={payload['final_oof_roc_auc']:.6f} | "
        f"lift_vs_ml02={payload['lift_vs_ml02_benchmark']:+.6f} | "
        f"lift_vs_ml03={payload['lift_vs_ml03_benchmark']:+.6f} | "
        f"submission_updated={payload['submission_updated']}"
    )


if __name__ == "__main__":
    main()
