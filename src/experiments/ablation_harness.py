"""Atomic ablation evaluation harness for Home Credit Default Risk using Polars and NumPy."""

from __future__ import annotations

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
    write_and_log_artifact,
)
from src.validation import (
    CVConfig,
    encode_polars_for_lgbm,
    evaluate_predictions_by_slice,
    get_cv_splits,
)

DEFAULT_BASELINE_OOF_ROC_AUC: float = 0.758333
DEFAULT_BASELINE_STD_FOLD_ROC_AUC: float = 0.003298
PROMOTION_MIN_DELTA_AUC: float = 0.0002
_FLOAT_TOL: float = 1e-12


def load_baseline_benchmark(
    baseline_metrics_path: str | Path = "reports/baseline_metrics.json",
) -> tuple[float, float]:
    """Load baseline OOF ROC-AUC and fold std from JSON, with deterministic fallback."""
    path = Path(baseline_metrics_path)
    if not path.is_file():
        return DEFAULT_BASELINE_OOF_ROC_AUC, DEFAULT_BASELINE_STD_FOLD_ROC_AUC

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return DEFAULT_BASELINE_OOF_ROC_AUC, DEFAULT_BASELINE_STD_FOLD_ROC_AUC

    cv_metrics = payload.get("cv_metrics", {})
    oof_auc = payload.get("oof_roc_auc", cv_metrics.get("oof_roc_auc"))
    std_auc = payload.get("std_fold_roc_auc", cv_metrics.get("std_fold_roc_auc"))

    if oof_auc is None or std_auc is None:
        return DEFAULT_BASELINE_OOF_ROC_AUC, DEFAULT_BASELINE_STD_FOLD_ROC_AUC

    return float(oof_auc), float(std_auc)


def decide_promotion(delta_oof_auc: float, delta_std: float) -> tuple[bool, str]:
    """Apply deterministic promotion rule based on OOF ROC-AUC lift and fold std delta."""
    promoted = (delta_oof_auc >= PROMOTION_MIN_DELTA_AUC - _FLOAT_TOL) or (
        delta_oof_auc >= -_FLOAT_TOL and delta_std < -_FLOAT_TOL
    )
    verdict = "PROMOTED" if promoted else "REJECTED"
    return promoted, verdict


def _get_ablation_lgbm_params(seed: int, fold_idx: int) -> dict[str, Any]:
    """Return exact baseline LightGBM hyperparameters for fold `fold_idx`."""
    return {
        "n_estimators": 3000,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": -1,
        "subsample_for_bin": 50000,
        "colsample_bytree": 0.75,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_alpha": 1.0,
        "reg_lambda": 2.0,
        "min_child_samples": 50,
        "random_state": seed + fold_idx,
        "n_jobs": 4,
        "importance_type": "gain",
        "verbose": -1,
    }


def _validate_candidate_dataframe(
    train_candidate: pl.DataFrame,
    added_features: list[str],
    reference_train_path: str | Path | None,
) -> pl.DataFrame | None:
    """Validate required columns, added features, and alignment with reference train parquet."""
    required_cols = {"SK_ID_CURR", "TARGET"}
    missing_required = required_cols - set(train_candidate.columns)
    if missing_required:
        raise ValueError(f"train_candidate missing required columns: {sorted(missing_required)}")

    missing_added = [c for c in added_features if c not in train_candidate.columns]
    if missing_added:
        raise ValueError(f"added_features missing from train_candidate: {missing_added}")

    if reference_train_path is None:
        return None

    ref_path = Path(reference_train_path)
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference train parquet not found: {ref_path}")

    ref_df = pl.read_parquet(ref_path, columns=["SK_ID_CURR", "TARGET"])
    if train_candidate.height != ref_df.height:
        raise ValueError(
            f"Row count mismatch: train_candidate has {train_candidate.height} rows, "
            f"expected {ref_df.height} from {ref_path}."
        )
    if not np.array_equal(
        train_candidate["SK_ID_CURR"].to_numpy(),
        ref_df["SK_ID_CURR"].to_numpy(),
    ):
        raise ValueError("SK_ID_CURR alignment mismatch against reference train parquet.")
    if not np.array_equal(
        train_candidate["TARGET"].to_numpy(),
        ref_df["TARGET"].to_numpy(),
    ):
        raise ValueError("TARGET alignment mismatch against reference train parquet.")

    return ref_df


def evaluate_ablation_candidate(
    experiment_id: str,
    train_candidate: pl.DataFrame,
    added_features: list[str],
    run_name: str,
    baseline_metrics_path: str | Path = "reports/baseline_metrics.json",
    output_json_path: str | Path | None = None,
    seed: int = 42,
    n_splits: int = 5,
    reference_train_path: str | Path | None = "data/processed/train_fe.parquet",
) -> dict[str, Any]:
    """Evaluate a candidate feature set via 5-fold LightGBM CV against the baseline benchmark."""
    _validate_candidate_dataframe(
        train_candidate=train_candidate,
        added_features=added_features,
        reference_train_path=reference_train_path,
    )

    baseline_oof_auc, baseline_std = load_baseline_benchmark(baseline_metrics_path)

    cv_config = CVConfig(strategy="stratified_kfold", n_splits=n_splits, random_state=seed)
    splits = get_cv_splits(train_candidate, target_col="TARGET", config=cv_config)

    excluded = {"SK_ID_CURR", "TARGET"}
    feature_cols = [c for c in train_candidate.columns if c not in excluded]
    if not feature_cols:
        raise ValueError("No predictor columns found in train_candidate.")

    x_train, _, feature_names, categorical_indices = encode_polars_for_lgbm(
        train_df=train_candidate,
        test_df=None,
        feature_cols=feature_cols,
    )
    y_train = train_candidate["TARGET"].to_numpy().astype(np.int32)

    oof_preds = np.zeros(train_candidate.height, dtype=np.float64)
    fold_roc_aucs: list[float] = []
    best_iterations: list[int] = []
    gain_importances = np.zeros(len(feature_names), dtype=np.float64)

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        model = lgb.LGBMClassifier(**_get_ablation_lgbm_params(seed=seed, fold_idx=fold_idx))
        fit_kwargs: dict[str, Any] = {
            "eval_set": [(x_train[val_idx], y_train[val_idx])],
            "eval_metric": "auc",
            "callbacks": [lgb.early_stopping(100, verbose=False)],
            "feature_name": feature_names,
        }
        if categorical_indices:
            fit_kwargs["categorical_feature"] = categorical_indices

        model.fit(x_train[tr_idx], y_train[tr_idx], **fit_kwargs)

        val_preds = model.predict_proba(x_train[val_idx])[:, 1]
        oof_preds[val_idx] = val_preds
        fold_roc_aucs.append(float(roc_auc_score(y_train[val_idx], val_preds)))
        best_iterations.append(int(model.best_iteration_ or 3000))
        gain_importances += model.booster_.feature_importance(importance_type="gain") / n_splits

    oof_roc_auc = float(roc_auc_score(y_train, oof_preds))
    mean_fold_roc_auc = float(np.mean(fold_roc_aucs))
    std_fold_roc_auc = float(np.std(fold_roc_aucs))

    delta_oof_auc = float(oof_roc_auc - baseline_oof_auc)
    delta_std = float(std_fold_roc_auc - baseline_std)
    promoted, verdict = decide_promotion(delta_oof_auc=delta_oof_auc, delta_std=delta_std)

    total_gain = float(np.sum(gain_importances))
    name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
    overall_order = np.argsort(gain_importances)[::-1]
    overall_rank_map = {feature_names[idx]: rank + 1 for rank, idx in enumerate(overall_order)}

    added_gain_records: list[dict[str, Any]] = []
    added_gain_sum = 0.0
    for feat in added_features:
        mean_gain = float(gain_importances[name_to_idx[feat]])
        added_gain_sum += mean_gain
        gain_pct = float((mean_gain / total_gain) * 100.0) if total_gain > 0.0 else 0.0
        added_gain_records.append(
            {
                "feature": feat,
                "mean_gain": mean_gain,
                "gain_pct": gain_pct,
                "overall_rank": int(overall_rank_map[feat]),
            }
        )

    added_gain_records.sort(key=lambda item: item["mean_gain"], reverse=True)
    for rank_idx, record in enumerate(added_gain_records, start=1):
        record["added_rank"] = rank_idx

    added_features_gain_share = (
        float((added_gain_sum / total_gain) * 100.0) if total_gain > 0.0 else 0.0
    )

    report_payload: dict[str, Any] = {
        "experiment_id": experiment_id,
        "run_name": run_name,
        "baseline_benchmark": {
            "oof_roc_auc": baseline_oof_auc,
            "std_fold_roc_auc": baseline_std,
            "source": str(baseline_metrics_path),
        },
        "cv_config": {
            "strategy": cv_config.strategy,
            "n_splits": n_splits,
            "seed": seed,
        },
        "oof_roc_auc": oof_roc_auc,
        "mean_fold_roc_auc": mean_fold_roc_auc,
        "std_fold_roc_auc": std_fold_roc_auc,
        "fold_roc_aucs": fold_roc_aucs,
        "delta_oof_auc": delta_oof_auc,
        "delta_std": delta_std,
        "promoted": promoted,
        "verdict": verdict,
        "added_features": list(added_features),
        "added_feature_count": len(added_features),
        "added_features_gain_share": added_features_gain_share,
        "added_features_gain_ranking": added_gain_records,
        "feature_count": len(feature_names),
        "categorical_feature_count": len(categorical_indices),
        "best_iterations": best_iterations,
    }

    with init_mlflow_run(run_name=run_name, tags={"verdict": verdict, "experiment_id": experiment_id}) as run:
        report_payload["mlflow_run_id"] = run.info.run_id
        if reference_train_path is not None and Path(reference_train_path).is_file():
            log_dataset_version(
                df=train_candidate,
                file_path=reference_train_path,
                dataset_name="train_fe_base",
            )

        mlflow.log_params(
            {
                "experiment_id": experiment_id,
                "seed": seed,
                "n_splits": n_splits,
                "feature_count": len(feature_names),
                "categorical_feature_count": len(categorical_indices),
                "added_features": json.dumps(list(added_features)),
                "baseline_oof_roc_auc": baseline_oof_auc,
                "baseline_std_fold_roc_auc": baseline_std,
            }
        )
        mlflow.log_metrics(
            {
                "oof_roc_auc": oof_roc_auc,
                "mean_fold_roc_auc": mean_fold_roc_auc,
                "std_fold_roc_auc": std_fold_roc_auc,
                "delta_oof_auc": delta_oof_auc,
                "delta_std": delta_std,
                "added_feature_count": float(len(added_features)),
                "added_features_gain_share": added_features_gain_share,
            }
        )
        if output_json_path is not None:
            write_and_log_artifact(
                content=json.dumps(report_payload, indent=2),
                output_path=output_json_path,
            )

    return {
        **report_payload,
        "oof_preds": oof_preds,
    }


def evaluate_slice_lift(
    train_df: pl.DataFrame,
    oof_preds: np.ndarray,
    slice_col: str,
    min_count: int = 100,
) -> list[dict[str, Any]]:
    """Compute ROC-AUC and positive rate across sub-populations of `slice_col`."""
    if "TARGET" not in train_df.columns:
        raise ValueError("Target column 'TARGET' not found in train_df.")
    y_true = train_df["TARGET"].to_numpy()
    return evaluate_predictions_by_slice(
        df=train_df,
        y_true=y_true,
        y_pred=oof_preds,
        slice_col=slice_col,
        min_count=min_count,
    )
