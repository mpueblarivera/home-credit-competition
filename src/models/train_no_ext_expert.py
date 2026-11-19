"""Orthogonal No-EXT_SOURCE LightGBM expert trained on v3 features without external bureau signals."""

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

EXT_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = ("EXT_SOURCE", "EXT_MEAN")
EXCLUDED_BASE_COLS: frozenset[str] = frozenset({"SK_ID_CURR", "TARGET"})

DEFAULT_NO_EXT_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 3000,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "colsample_bytree": 0.75,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_alpha": 1.5,
    "reg_lambda": 3.0,
    "min_child_samples": 60,
    "n_jobs": 4,
    "verbose": -1,
}


def select_no_ext_features(columns: list[str]) -> tuple[list[str], list[str]]:
    """Return non-bureau feature columns and excluded EXT_SOURCE/EXT_MEAN columns."""
    excluded_ext_cols = [
        col
        for col in columns
        if col not in EXCLUDED_BASE_COLS
        and any(sub in col for sub in EXT_FORBIDDEN_SUBSTRINGS)
    ]
    feature_cols = [
        col
        for col in columns
        if col not in EXCLUDED_BASE_COLS
        and not any(sub in col for sub in EXT_FORBIDDEN_SUBSTRINGS)
    ]

    assert not any(
        sub in col for col in feature_cols for sub in EXT_FORBIDDEN_SUBSTRINGS
    ), "External bureau column leaked into no-EXT feature set."

    if not feature_cols:
        raise ValueError("No eligible non-EXT feature columns found.")

    return feature_cols, excluded_ext_cols


def compute_slice_auc_missing_ge_2(
    df: pl.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[float, int]:
    """Compute ROC-AUC on the slice where EXT_SOURCE_MISSING_COUNT >= 2."""
    if "EXT_SOURCE_MISSING_COUNT" not in df.columns:
        raise ValueError("Column 'EXT_SOURCE_MISSING_COUNT' is required for slice evaluation.")

    mask = (df["EXT_SOURCE_MISSING_COUNT"] >= 2).to_numpy()
    slice_count = int(np.sum(mask))
    if slice_count == 0:
        raise ValueError("Slice EXT_SOURCE_MISSING_COUNT >= 2 has 0 rows.")

    y_slice = y_true[mask]
    if np.unique(y_slice).size < 2:
        raise ValueError("Slice EXT_SOURCE_MISSING_COUNT >= 2 does not contain both classes.")

    slice_auc = float(roc_auc_score(y_slice, y_pred[mask]))
    return slice_auc, slice_count


def train_no_ext_cv(
    x_train: np.ndarray,
    y_train: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    feature_names: list[str],
    categorical_indices: list[int],
    x_test: np.ndarray | None = None,
    params: dict[str, Any] | None = None,
    early_stopping_rounds: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Train 5-fold LightGBM on non-EXT features and return OOF/test predictions and importances."""
    assert not any(
        sub in col for col in feature_names for sub in EXT_FORBIDDEN_SUBSTRINGS
    ), "External bureau column detected in training feature_names."

    base_params = dict(DEFAULT_NO_EXT_LGBM_PARAMS)
    if params is not None:
        base_params.update(params)

    n_splits = len(splits)
    oof_preds = np.zeros(x_train.shape[0], dtype=np.float64)
    test_preds = np.zeros(x_test.shape[0], dtype=np.float64) if x_test is not None else None
    fold_roc_aucs: list[float] = []
    best_iterations: list[int] = []
    importance_sum = np.zeros(len(feature_names), dtype=np.float64)

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        fold_params: dict[str, Any] = {
            **base_params,
            "random_state": seed + fold_idx,
            "importance_type": "gain",
        }
        model = lgb.LGBMClassifier(**fold_params)

        fit_kwargs: dict[str, Any] = {
            "eval_set": [(x_train[val_idx], y_train[val_idx])],
            "eval_metric": "auc",
            "callbacks": [lgb.early_stopping(early_stopping_rounds, verbose=False)],
            "feature_name": feature_names,
        }
        if categorical_indices:
            fit_kwargs["categorical_feature"] = categorical_indices

        model.fit(x_train[tr_idx], y_train[tr_idx], **fit_kwargs)

        val_preds = model.predict_proba(x_train[val_idx])[:, 1]
        oof_preds[val_idx] = val_preds
        fold_roc_aucs.append(float(roc_auc_score(y_train[val_idx], val_preds)))
        best_iterations.append(int(model.best_iteration_ or base_params["n_estimators"]))
        importance_sum += np.asarray(model.feature_importances_, dtype=np.float64)

        if test_preds is not None and x_test is not None:
            test_preds += model.predict_proba(x_test)[:, 1] / n_splits

    mean_importances = importance_sum / float(n_splits)
    ranked_indices = np.argsort(mean_importances)[::-1][:15]
    top_15_features = [
        {
            "feature": feature_names[int(idx)],
            "importance_gain": float(mean_importances[int(idx)]),
        }
        for idx in ranked_indices
    ]

    oof_roc_auc = float(roc_auc_score(y_train, oof_preds))
    return {
        "oof_preds": oof_preds,
        "test_preds": test_preds,
        "no_ext_oof_roc_auc": oof_roc_auc,
        "fold_roc_aucs": fold_roc_aucs,
        "mean_fold_roc_auc": float(np.mean(fold_roc_aucs)),
        "std_fold_roc_auc": float(np.std(fold_roc_aucs)),
        "best_iterations": best_iterations,
        "top_15_features": top_15_features,
    }


def run_no_ext_expert_pipeline(
    run_name: str = "no_ext_expert_v3",
    n_splits: int = 5,
    seed: int = 42,
    train_path: str | Path = "data/processed/train_fe_v3.parquet",
    test_path: str | Path = "data/processed/test_fe_v3.parquet",
    oof_output_path: str | Path = "output/oof_no_ext_expert.parquet",
    test_output_path: str | Path = "output/test_no_ext_expert.parquet",
    report_path: str | Path = "reports/models/no_ext_expert.json",
) -> dict[str, Any]:
    """Train the orthogonal No-EXT_SOURCE LightGBM expert, save outputs, and log to MLflow."""
    train_pq = Path(train_path)
    test_pq = Path(test_path)
    train_df = pl.read_parquet(train_pq)
    test_df = pl.read_parquet(test_pq)

    cv_config = CVConfig(strategy="stratified_kfold", n_splits=n_splits, random_state=seed)
    splits = get_cv_splits(train_df, target_col="TARGET", config=cv_config)

    feature_cols, excluded_ext_cols = select_no_ext_features(train_df.columns)
    assert not any(
        sub in col for col in feature_cols for sub in EXT_FORBIDDEN_SUBSTRINGS
    ), "External bureau column leaked into feature_cols."

    x_train, x_test, feature_names, categorical_indices = encode_polars_for_lgbm(
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
    )
    assert x_test is not None
    y_train = train_df["TARGET"].to_numpy().astype(np.int32)

    cv_res = train_no_ext_cv(
        x_train=x_train,
        y_train=y_train,
        splits=splits,
        feature_names=feature_names,
        categorical_indices=categorical_indices,
        x_test=x_test,
        params=DEFAULT_NO_EXT_LGBM_PARAMS,
        early_stopping_rounds=100,
        seed=seed,
    )
    assert cv_res["test_preds"] is not None

    slice_auc_missing_ge_2, slice_missing_ge_2_rows = compute_slice_auc_missing_ge_2(
        df=train_df,
        y_true=y_train,
        y_pred=cv_res["oof_preds"],
    )

    oof_df = pl.DataFrame(
        {
            "SK_ID_CURR": train_df["SK_ID_CURR"],
            "TARGET": train_df["TARGET"],
            "pred_no_ext": cv_res["oof_preds"],
        }
    )
    test_pred_df = pl.DataFrame(
        {
            "SK_ID_CURR": test_df["SK_ID_CURR"],
            "pred_no_ext": cv_res["test_preds"],
        }
    )

    oof_out = Path(oof_output_path)
    test_out = Path(test_output_path)
    oof_out.parent.mkdir(parents=True, exist_ok=True)
    test_out.parent.mkdir(parents=True, exist_ok=True)
    oof_df.write_parquet(oof_out)
    test_pred_df.write_parquet(test_out)

    no_ext_oof_roc_auc = float(cv_res["no_ext_oof_roc_auc"])
    fold_roc_aucs = [float(v) for v in cv_res["fold_roc_aucs"]]

    with init_mlflow_run(
        run_name=run_name,
        tags={
            "model_family": "lightgbm",
            "expert": "no_ext_source",
            "features": "v3",
        },
    ):
        train_meta = log_dataset_version(train_df, train_pq, "train_fe_v3")
        test_meta = log_dataset_version(test_df, test_pq, "test_fe_v3")

        mlflow.log_params(
            {
                **DEFAULT_NO_EXT_LGBM_PARAMS,
                "early_stopping_rounds": 100,
                "n_splits": n_splits,
                "seed": seed,
                "feature_count": len(feature_names),
                "excluded_ext_feature_count": len(excluded_ext_cols),
                "slice_missing_ge_2_rows": slice_missing_ge_2_rows,
            }
        )

        metrics_to_log: dict[str, float] = {
            "no_ext_oof_roc_auc": no_ext_oof_roc_auc,
            "slice_auc_missing_ge_2": slice_auc_missing_ge_2,
            "mean_fold_roc_auc": float(cv_res["mean_fold_roc_auc"]),
            "std_fold_roc_auc": float(cv_res["std_fold_roc_auc"]),
        }
        for fold_idx, fold_auc in enumerate(fold_roc_aucs):
            metrics_to_log[f"fold_{fold_idx}_roc_auc"] = fold_auc
        mlflow.log_metrics(metrics_to_log)

        log_existing_file_artifact(oof_out, artifact_subdir="predictions")
        log_existing_file_artifact(test_out, artifact_subdir="predictions")

        report_payload: dict[str, Any] = {
            "run_name": run_name,
            "model_family": "lightgbm",
            "expert_type": "no_ext_source",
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
            },
            "feature_selection": {
                "feature_count": len(feature_names),
                "excluded_ext_feature_count": len(excluded_ext_cols),
                "excluded_ext_features": excluded_ext_cols,
            },
            "hyperparameters": {
                **DEFAULT_NO_EXT_LGBM_PARAMS,
                "early_stopping_rounds": 100,
            },
            "best_iterations": cv_res["best_iterations"],
            "no_ext_oof_roc_auc": no_ext_oof_roc_auc,
            "slice_auc_missing_ge_2": slice_auc_missing_ge_2,
            "slice_missing_ge_2_rows": slice_missing_ge_2_rows,
            "fold_roc_aucs": fold_roc_aucs,
            "mean_fold_roc_auc": float(cv_res["mean_fold_roc_auc"]),
            "std_fold_roc_auc": float(cv_res["std_fold_roc_auc"]),
            "top_15_features": cv_res["top_15_features"],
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
    """Parse CLI arguments for the No-EXT_SOURCE LightGBM expert."""
    parser = argparse.ArgumentParser(
        description="Train orthogonal No-EXT_SOURCE LightGBM expert on v3 features."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="no_ext_expert_v3",
        help="MLflow run name (default: no_ext_expert_v3).",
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
    """CLI entry point for the No-EXT_SOURCE LightGBM expert."""
    args = parse_args(argv)
    payload = run_no_ext_expert_pipeline(
        run_name=args.run_name,
        n_splits=args.n_splits,
        seed=args.seed,
    )
    print(
        f"No-EXT Expert completed: no_ext_oof_roc_auc={payload['no_ext_oof_roc_auc']:.6f}, "
        f"slice_auc_missing_ge_2={payload['slice_auc_missing_ge_2']:.6f}"
    )


if __name__ == "__main__":
    main()
