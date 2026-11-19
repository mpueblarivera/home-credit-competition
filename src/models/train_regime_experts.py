"""Regime-Specific Mixture of Experts (LightGBM) trained sequentially on v3 features."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import lightgbm as lgb
import mlflow
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from src.utils.mlflow_tracking import (
    init_mlflow_run,
    log_dataset_version,
    log_existing_file_artifact,
    write_and_log_artifact,
)
from src.validation import CVConfig, encode_polars_for_lgbm, get_cv_splits

EXCLUDED_BASE_COLS: frozenset[str] = frozenset({"SK_ID_CURR", "TARGET"})

SMALL_REGIME_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 3000,
    "learning_rate": 0.025,
    "num_leaves": 15,
    "min_child_samples": 80,
    "colsample_bytree": 0.75,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_alpha": 2.0,
    "reg_lambda": 5.0,
    "n_jobs": 4,
    "verbose": -1,
}

LARGE_REGIME_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 3000,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 60,
    "colsample_bytree": 0.75,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_alpha": 1.5,
    "reg_lambda": 3.0,
    "n_jobs": 4,
    "verbose": -1,
}


def get_employment_anom_mask(df: pl.DataFrame) -> np.ndarray:
    """Return boolean mask for DAYS_EMPLOYED_ANOM == 1 (or null DAYS_EMPLOYED in v3)."""
    if "DAYS_EMPLOYED_ANOM" in df.columns:
        return (df["DAYS_EMPLOYED_ANOM"] == 1).fill_null(False).to_numpy()
    if "DAYS_EMPLOYED" in df.columns:
        return df["DAYS_EMPLOYED"].is_null().to_numpy()
    raise ValueError(
        "DataFrame must contain 'DAYS_EMPLOYED_ANOM' or 'DAYS_EMPLOYED' for employment regime."
    )


def get_bureau_missing_ge_2_mask(df: pl.DataFrame) -> np.ndarray:
    """Return boolean mask for EXT_SOURCE_MISSING_COUNT >= 2."""
    if "EXT_SOURCE_MISSING_COUNT" not in df.columns:
        raise ValueError(
            "DataFrame must contain 'EXT_SOURCE_MISSING_COUNT' for bureau coverage regime."
        )
    return (df["EXT_SOURCE_MISSING_COUNT"] >= 2).fill_null(False).to_numpy()


def compute_mask_roc_auc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    mask_name: str,
) -> tuple[float, int]:
    """Compute ROC-AUC on a boolean slice mask."""
    count = int(np.sum(mask))
    if count == 0:
        raise ValueError(f"Slice '{mask_name}' has 0 rows.")
    y_slice = y_true[mask]
    if np.unique(y_slice).size < 2:
        raise ValueError(f"Slice '{mask_name}' does not contain both classes.")
    return float(roc_auc_score(y_slice, y_pred[mask])), count


def _fit_single_regime_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    tr_regime_idx: np.ndarray,
    val_regime_idx: np.ndarray,
    feature_names: list[str],
    categorical_indices: list[int],
    params: dict[str, Any],
    early_stopping_rounds: int,
    random_state: int,
    x_test_regime: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Fit one LightGBM model on a single fold and regime subset."""
    if tr_regime_idx.size == 0:
        raise ValueError("Training regime subset is empty for fold.")
    if np.intersect1d(tr_regime_idx, val_regime_idx).size > 0:
        raise AssertionError("Data leakage detected: validation indices found in training indices.")

    fold_params: dict[str, Any] = {
        **params,
        "random_state": random_state,
        "importance_type": "gain",
    }
    model = lgb.LGBMClassifier(**fold_params)

    fit_kwargs: dict[str, Any] = {
        "feature_name": feature_names,
    }
    if categorical_indices:
        fit_kwargs["categorical_feature"] = categorical_indices

    if val_regime_idx.size > 0 and np.unique(y_train[val_regime_idx]).size >= 2:
        fit_kwargs["eval_set"] = [(x_train[val_regime_idx], y_train[val_regime_idx])]
        fit_kwargs["eval_metric"] = "auc"
        fit_kwargs["callbacks"] = [lgb.early_stopping(early_stopping_rounds, verbose=False)]

    model.fit(x_train[tr_regime_idx], y_train[tr_regime_idx], **fit_kwargs)

    val_preds = (
        model.predict_proba(x_train[val_regime_idx])[:, 1]
        if val_regime_idx.size > 0
        else np.empty(0, dtype=np.float64)
    )
    test_preds = (
        model.predict_proba(x_test_regime)[:, 1]
        if x_test_regime is not None and x_test_regime.shape[0] > 0
        else None
    )
    best_iter = int(getattr(model, "best_iteration_", None) or params["n_estimators"])
    return val_preds, test_preds, best_iter


def train_regime_expert_cv(
    x_train: np.ndarray,
    y_train: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    regime_mask_train: np.ndarray,
    feature_names: list[str],
    categorical_indices: list[int],
    x_test: np.ndarray | None = None,
    regime_mask_test: np.ndarray | None = None,
    small_regime_params: dict[str, Any] | None = None,
    large_regime_params: dict[str, Any] | None = None,
    early_stopping_rounds: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Train 5-fold regime-routed LightGBM expert (small vs large regime per fold)."""
    if regime_mask_train.shape != (x_train.shape[0],):
        raise ValueError("regime_mask_train length must match x_train rows.")
    if x_test is not None and regime_mask_test is None:
        raise ValueError("regime_mask_test is required when x_test is provided.")
    if x_test is not None and regime_mask_test is not None and regime_mask_test.shape != (x_test.shape[0],):
        raise ValueError("regime_mask_test length must match x_test rows.")

    resolved_small = dict(SMALL_REGIME_LGBM_PARAMS)
    if small_regime_params is not None:
        resolved_small.update(small_regime_params)

    resolved_large = dict(LARGE_REGIME_LGBM_PARAMS)
    if large_regime_params is not None:
        resolved_large.update(large_regime_params)

    n_splits = len(splits)
    oof_preds = np.zeros(x_train.shape[0], dtype=np.float64)
    oof_filled = np.zeros(x_train.shape[0], dtype=bool)
    test_preds = np.zeros(x_test.shape[0], dtype=np.float64) if x_test is not None else None

    fold_roc_aucs: list[float] = []
    best_iters_small: list[int] = []
    best_iters_large: list[int] = []
    fold_routing_audit: list[dict[str, int]] = []

    x_test_small = (
        x_test[regime_mask_test]
        if x_test is not None and regime_mask_test is not None
        else None
    )
    x_test_large = (
        x_test[~regime_mask_test]
        if x_test is not None and regime_mask_test is not None
        else None
    )

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        if np.intersect1d(tr_idx, val_idx).size > 0:
            raise AssertionError(f"Fold {fold_idx}: tr_idx and val_idx overlap.")

        tr_small_idx = tr_idx[regime_mask_train[tr_idx]]
        val_small_idx = val_idx[regime_mask_train[val_idx]]
        tr_large_idx = tr_idx[~regime_mask_train[tr_idx]]
        val_large_idx = val_idx[~regime_mask_train[val_idx]]

        val_small_preds, test_small_preds, iter_small = _fit_single_regime_fold(
            x_train=x_train,
            y_train=y_train,
            tr_regime_idx=tr_small_idx,
            val_regime_idx=val_small_idx,
            feature_names=feature_names,
            categorical_indices=categorical_indices,
            params=resolved_small,
            early_stopping_rounds=early_stopping_rounds,
            random_state=seed + fold_idx,
            x_test_regime=x_test_small,
        )
        val_large_preds, test_large_preds, iter_large = _fit_single_regime_fold(
            x_train=x_train,
            y_train=y_train,
            tr_regime_idx=tr_large_idx,
            val_regime_idx=val_large_idx,
            feature_names=feature_names,
            categorical_indices=categorical_indices,
            params=resolved_large,
            early_stopping_rounds=early_stopping_rounds,
            random_state=seed + 100 + fold_idx,
            x_test_regime=x_test_large,
        )

        if val_small_idx.size > 0:
            oof_preds[val_small_idx] = val_small_preds
            oof_filled[val_small_idx] = True
        if val_large_idx.size > 0:
            oof_preds[val_large_idx] = val_large_preds
            oof_filled[val_large_idx] = True

        if test_preds is not None and regime_mask_test is not None:
            if test_small_preds is not None:
                test_preds[regime_mask_test] += test_small_preds / n_splits
            if test_large_preds is not None:
                test_preds[~regime_mask_test] += test_large_preds / n_splits

        fold_roc_aucs.append(float(roc_auc_score(y_train[val_idx], oof_preds[val_idx])))
        best_iters_small.append(iter_small)
        best_iters_large.append(iter_large)
        fold_routing_audit.append(
            {
                "fold": fold_idx,
                "tr_small": int(tr_small_idx.size),
                "val_small": int(val_small_idx.size),
                "tr_large": int(tr_large_idx.size),
                "val_large": int(val_large_idx.size),
            }
        )

    if not np.all(oof_filled):
        raise RuntimeError("Not all validation rows received OOF predictions.")

    oof_roc_auc = float(roc_auc_score(y_train, oof_preds))
    small_auc, small_rows = compute_mask_roc_auc(
        y_train, oof_preds, regime_mask_train, "small_regime"
    )
    large_auc, large_rows = compute_mask_roc_auc(
        y_train, oof_preds, ~regime_mask_train, "large_regime"
    )

    return {
        "oof_preds": oof_preds,
        "test_preds": test_preds,
        "oof_roc_auc": oof_roc_auc,
        "small_regime_roc_auc": small_auc,
        "small_regime_rows": small_rows,
        "large_regime_roc_auc": large_auc,
        "large_regime_rows": large_rows,
        "fold_roc_aucs": fold_roc_aucs,
        "mean_fold_roc_auc": float(np.mean(fold_roc_aucs)),
        "std_fold_roc_auc": float(np.std(fold_roc_aucs)),
        "best_iterations_small_regime": best_iters_small,
        "best_iterations_large_regime": best_iters_large,
        "fold_routing_audit": fold_routing_audit,
    }


def _evaluate_reference_oofs(
    train_ids: np.ndarray,
    y_train: np.ndarray,
    emp_mask: np.ndarray,
    bureau_mask: np.ndarray,
    lgbm_oof_path: str | Path = "output/oof_lgbm_optuna.parquet",
    xgb_oof_path: str | Path = "output/oof_xgb_optuna.parquet",
) -> dict[str, Any]:
    """Evaluate global and slice ROC-AUC for reference global models (LGBM & XGB)."""
    refs: dict[str, tuple[Path, str]] = {
        "lgbm_optuna": (Path(lgbm_oof_path), "pred_lgbm"),
        "xgb_optuna": (Path(xgb_oof_path), "pred_xgb"),
    }
    out: dict[str, Any] = {}
    for name, (path, pred_col) in refs.items():
        if not path.is_file():
            continue
        ref_df = pl.read_parquet(path, columns=["SK_ID_CURR", pred_col])
        if not np.array_equal(ref_df["SK_ID_CURR"].to_numpy(), train_ids):
            aligned_df = pl.DataFrame({"SK_ID_CURR": train_ids}).join(
                ref_df, on="SK_ID_CURR", how="left"
            )
            preds = aligned_df[pred_col].to_numpy()
        else:
            preds = ref_df[pred_col].to_numpy()

        global_auc = float(roc_auc_score(y_train, preds))
        emp_anom_auc, _ = compute_mask_roc_auc(y_train, preds, emp_mask, "DAYS_EMPLOYED_ANOM == 1")
        bureau_miss_auc, _ = compute_mask_roc_auc(
            y_train, preds, bureau_mask, "EXT_SOURCE_MISSING_COUNT >= 2"
        )
        out[name] = {
            "global_oof_roc_auc": global_auc,
            "slice_days_employed_anom_1_auc": emp_anom_auc,
            "slice_ext_missing_ge_2_auc": bureau_miss_auc,
        }
    return out


def run_regime_experts_pipeline(
    run_name: str = "regime_experts_v3",
    n_splits: int = 5,
    seed: int = 42,
    train_path: str | Path = "data/processed/train_fe_v3.parquet",
    test_path: str | Path = "data/processed/test_fe_v3.parquet",
    oof_output_path: str | Path = "output/oof_regime_experts.parquet",
    test_output_path: str | Path = "output/test_regime_experts.parquet",
    report_path: str | Path = "reports/models/regime_experts.json",
    lgbm_oof_path: str | Path = "output/oof_lgbm_optuna.parquet",
    xgb_oof_path: str | Path = "output/oof_xgb_optuna.parquet",
) -> dict[str, Any]:
    """Train employment and bureau-coverage regime experts sequentially, save outputs, and log."""
    train_pq = Path(train_path)
    test_pq = Path(test_path)
    train_df = pl.read_parquet(train_pq)
    test_df = pl.read_parquet(test_pq)

    cv_config = CVConfig(strategy="stratified_kfold", n_splits=n_splits, random_state=seed)
    splits = get_cv_splits(train_df, target_col="TARGET", config=cv_config)

    feature_cols = [col for col in train_df.columns if col not in EXCLUDED_BASE_COLS]
    x_train, x_test, feature_names, categorical_indices = encode_polars_for_lgbm(
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
    )
    assert x_test is not None
    y_train = train_df["TARGET"].to_numpy().astype(np.int32)
    train_ids = train_df["SK_ID_CURR"].to_numpy()

    emp_mask_train = get_employment_anom_mask(train_df)
    emp_mask_test = get_employment_anom_mask(test_df)
    bureau_mask_train = get_bureau_missing_ge_2_mask(train_df)
    bureau_mask_test = get_bureau_missing_ge_2_mask(test_df)

    # 1. Employment Regime Expert (DAYS_EMPLOYED_ANOM == 1 vs 0)
    emp_res = train_regime_expert_cv(
        x_train=x_train,
        y_train=y_train,
        splits=splits,
        regime_mask_train=emp_mask_train,
        feature_names=feature_names,
        categorical_indices=categorical_indices,
        x_test=x_test,
        regime_mask_test=emp_mask_test,
        small_regime_params=SMALL_REGIME_LGBM_PARAMS,
        large_regime_params=LARGE_REGIME_LGBM_PARAMS,
        early_stopping_rounds=100,
        seed=seed,
    )
    assert emp_res["test_preds"] is not None

    # 2. Bureau Coverage Regime Expert (EXT_SOURCE_MISSING_COUNT >= 2 vs < 2)
    bureau_res = train_regime_expert_cv(
        x_train=x_train,
        y_train=y_train,
        splits=splits,
        regime_mask_train=bureau_mask_train,
        feature_names=feature_names,
        categorical_indices=categorical_indices,
        x_test=x_test,
        regime_mask_test=bureau_mask_test,
        small_regime_params=SMALL_REGIME_LGBM_PARAMS,
        large_regime_params=LARGE_REGIME_LGBM_PARAMS,
        early_stopping_rounds=100,
        seed=seed + 1000,
    )
    assert bureau_res["test_preds"] is not None

    # Cross-slice evaluation for completeness
    emp_on_bureau_miss_auc, _ = compute_mask_roc_auc(
        y_train, emp_res["oof_preds"], bureau_mask_train, "EXT_SOURCE_MISSING_COUNT >= 2"
    )
    bureau_on_emp_anom_auc, _ = compute_mask_roc_auc(
        y_train, bureau_res["oof_preds"], emp_mask_train, "DAYS_EMPLOYED_ANOM == 1"
    )

    ref_evals = _evaluate_reference_oofs(
        train_ids=train_ids,
        y_train=y_train,
        emp_mask=emp_mask_train,
        bureau_mask=bureau_mask_train,
        lgbm_oof_path=lgbm_oof_path,
        xgb_oof_path=xgb_oof_path,
    )

    oof_df = pl.DataFrame(
        {
            "SK_ID_CURR": train_df["SK_ID_CURR"],
            "TARGET": train_df["TARGET"],
            "pred_regime_employed": emp_res["oof_preds"],
            "pred_regime_bureau": bureau_res["oof_preds"],
        }
    )
    test_pred_df = pl.DataFrame(
        {
            "SK_ID_CURR": test_df["SK_ID_CURR"],
            "pred_regime_employed": emp_res["test_preds"],
            "pred_regime_bureau": bureau_res["test_preds"],
        }
    )

    oof_out = Path(oof_output_path)
    test_out = Path(test_output_path)

    with init_mlflow_run(
        run_name=run_name,
        tags={
            "model_family": "lightgbm",
            "expert": "regime_mixture_of_experts",
            "features": "v3",
        },
    ):
        oof_out.parent.mkdir(parents=True, exist_ok=True)
        test_out.parent.mkdir(parents=True, exist_ok=True)
        oof_df.write_parquet(oof_out)
        test_pred_df.write_parquet(test_out)

        train_meta = log_dataset_version(train_df, train_pq, "train_fe_v3")
        test_meta = log_dataset_version(test_df, test_pq, "test_fe_v3")

        mlflow.log_params(
            {
                "n_splits": n_splits,
                "seed": seed,
                "feature_count": len(feature_names),
                "small_num_leaves": SMALL_REGIME_LGBM_PARAMS["num_leaves"],
                "small_min_child_samples": SMALL_REGIME_LGBM_PARAMS["min_child_samples"],
                "small_reg_alpha": SMALL_REGIME_LGBM_PARAMS["reg_alpha"],
                "small_reg_lambda": SMALL_REGIME_LGBM_PARAMS["reg_lambda"],
                "small_learning_rate": SMALL_REGIME_LGBM_PARAMS["learning_rate"],
                "large_num_leaves": LARGE_REGIME_LGBM_PARAMS["num_leaves"],
                "large_min_child_samples": LARGE_REGIME_LGBM_PARAMS["min_child_samples"],
                "large_reg_alpha": LARGE_REGIME_LGBM_PARAMS["reg_alpha"],
                "large_reg_lambda": LARGE_REGIME_LGBM_PARAMS["reg_lambda"],
                "large_learning_rate": LARGE_REGIME_LGBM_PARAMS["learning_rate"],
                "emp_anom_1_rows": emp_res["small_regime_rows"],
                "bureau_missing_ge_2_rows": bureau_res["small_regime_rows"],
            }
        )

        metrics_to_log: dict[str, float] = {
            "regime_employed_oof_roc_auc": emp_res["oof_roc_auc"],
            "regime_employed_slice_anom_1_auc": emp_res["small_regime_roc_auc"],
            "regime_employed_slice_anom_0_auc": emp_res["large_regime_roc_auc"],
            "regime_bureau_oof_roc_auc": bureau_res["oof_roc_auc"],
            "regime_bureau_slice_missing_ge_2_auc": bureau_res["small_regime_roc_auc"],
            "regime_bureau_slice_missing_lt_2_auc": bureau_res["large_regime_roc_auc"],
        }
        for ref_name, ref_metrics in ref_evals.items():
            metrics_to_log[f"ref_{ref_name}_global_auc"] = ref_metrics["global_oof_roc_auc"]
            metrics_to_log[f"ref_{ref_name}_slice_anom_1_auc"] = ref_metrics[
                "slice_days_employed_anom_1_auc"
            ]
            metrics_to_log[f"ref_{ref_name}_slice_missing_ge_2_auc"] = ref_metrics[
                "slice_ext_missing_ge_2_auc"
            ]
        mlflow.log_metrics(metrics_to_log)

        log_existing_file_artifact(oof_out, artifact_subdir="predictions")
        log_existing_file_artifact(test_out, artifact_subdir="predictions")

        report_payload: dict[str, Any] = {
            "run_name": run_name,
            "model_family": "lightgbm",
            "expert_type": "regime_mixture_of_experts",
            "n_splits": n_splits,
            "seed": seed,
            "datasets": {
                "train_fe_v3_path": str(train_pq),
                "train_fe_v3_sha256": train_meta["train_fe_v3_sha256"],
                "train_rows": train_df.height,
                "train_cols": train_df.width,
                "test_fe_v3_path": str(test_pq),
                "test_fe_v3_sha256": test_meta["test_fe_v3_sha256"],
                "test_rows": test_df.height,
                "test_cols": test_df.width,
                "feature_count": len(feature_names),
            },
            "hyperparameters": {
                "small_regime": {**SMALL_REGIME_LGBM_PARAMS, "early_stopping_rounds": 100},
                "large_regime": {**LARGE_REGIME_LGBM_PARAMS, "early_stopping_rounds": 100},
            },
            "experts": {
                "regime_employed": {
                    "prediction_col": "pred_regime_employed",
                    "small_regime_definition": "DAYS_EMPLOYED_ANOM == 1 (DAYS_EMPLOYED is null in v3)",
                    "small_regime_rows": emp_res["small_regime_rows"],
                    "large_regime_rows": emp_res["large_regime_rows"],
                    "global_oof_roc_auc": emp_res["oof_roc_auc"],
                    "slice_days_employed_anom_1_auc": emp_res["small_regime_roc_auc"],
                    "slice_days_employed_anom_0_auc": emp_res["large_regime_roc_auc"],
                    "slice_ext_missing_ge_2_auc": emp_on_bureau_miss_auc,
                    "fold_roc_aucs": emp_res["fold_roc_aucs"],
                    "mean_fold_roc_auc": emp_res["mean_fold_roc_auc"],
                    "std_fold_roc_auc": emp_res["std_fold_roc_auc"],
                    "best_iterations_small_regime": emp_res["best_iterations_small_regime"],
                    "best_iterations_large_regime": emp_res["best_iterations_large_regime"],
                },
                "regime_bureau": {
                    "prediction_col": "pred_regime_bureau",
                    "small_regime_definition": "EXT_SOURCE_MISSING_COUNT >= 2",
                    "small_regime_rows": bureau_res["small_regime_rows"],
                    "large_regime_rows": bureau_res["large_regime_rows"],
                    "global_oof_roc_auc": bureau_res["oof_roc_auc"],
                    "slice_ext_missing_ge_2_auc": bureau_res["small_regime_roc_auc"],
                    "slice_ext_missing_lt_2_auc": bureau_res["large_regime_roc_auc"],
                    "slice_days_employed_anom_1_auc": bureau_on_emp_anom_auc,
                    "fold_roc_aucs": bureau_res["fold_roc_aucs"],
                    "mean_fold_roc_auc": bureau_res["mean_fold_roc_auc"],
                    "std_fold_roc_auc": bureau_res["std_fold_roc_auc"],
                    "best_iterations_small_regime": bureau_res["best_iterations_small_regime"],
                    "best_iterations_large_regime": bureau_res["best_iterations_large_regime"],
                },
            },
            "reference_global_models": ref_evals,
            "outputs": {
                "oof_parquet": str(oof_out),
                "test_parquet": str(test_out),
            },
        }

        write_and_log_artifact(
            content=json.dumps(report_payload, indent=2),
            output_path=report_path,
            artifact_subdir="reports",
        )

    return report_payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the regime-specific Mixture of Experts trainer."""
    parser = argparse.ArgumentParser(
        description="Train regime-specific LightGBM experts sequentially on v3 features."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="regime_experts_v3",
        help="MLflow run name (default: regime_experts_v3).",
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


def main() -> None:
    """CLI entry point for training regime-specific LightGBM experts."""
    args = parse_args()
    report = run_regime_experts_pipeline(
        run_name=args.run_name,
        n_splits=args.n_splits,
        seed=args.seed,
    )
    emp = report["experts"]["regime_employed"]
    bur = report["experts"]["regime_bureau"]
    print(
        f"[Regime Experts] pred_regime_employed global AUC={emp['global_oof_roc_auc']:.6f}, "
        f"DAYS_EMPLOYED_ANOM==1 AUC={emp['slice_days_employed_anom_1_auc']:.6f}"
    )
    print(
        f"[Regime Experts] pred_regime_bureau   global AUC={bur['global_oof_roc_auc']:.6f}, "
        f"EXT_MISSING>=2 AUC={bur['slice_ext_missing_ge_2_auc']:.6f}"
    )
    for ref_name, ref_m in report["reference_global_models"].items():
        print(
            f"[Reference {ref_name}] global AUC={ref_m['global_oof_roc_auc']:.6f}, "
            f"ANOM==1 AUC={ref_m['slice_days_employed_anom_1_auc']:.6f}, "
            f"EXT_MISSING>=2 AUC={ref_m['slice_ext_missing_ge_2_auc']:.6f}"
        )


if __name__ == "__main__":
    main()
