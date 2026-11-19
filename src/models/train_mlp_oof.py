"""Isolated 5-fold Tabular MLP OOF training pipeline using Polars, NumPy, and scikit-learn."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
import numpy as np
import polars as pl
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

from src.utils.mlflow_tracking import (
    init_mlflow_run,
    log_dataset_version,
    write_and_log_artifact,
)
from src.validation import CVConfig, get_cv_splits

DEFAULT_TRAIN_PATH = Path("data/processed/train_fe_v3.parquet")
DEFAULT_TEST_PATH = Path("data/processed/test_fe_v3.parquet")
DEFAULT_OOF_PATH = Path("output/oof_mlp.parquet")
DEFAULT_SUB_PATH = Path("output/test_mlp.parquet")
DEFAULT_REPORT_PATH = Path("reports/models/mlp_oof.json")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for 5-fold Tabular MLP training."""
    parser = argparse.ArgumentParser(description="Train 5-fold Tabular MLP OOF model.")
    parser.add_argument(
        "--run-name",
        type=str,
        default="mlp_oof_v3",
        help="MLflow run name.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for CV splits, QuantileTransformer, and MLPClassifier.",
    )
    return parser.parse_args()


def select_numeric_features(train_df: pl.DataFrame, test_df: pl.DataFrame) -> list[str]:
    """Select numeric feature columns shared by train and test, excluding IDs and target."""
    exclude_cols = {"SK_ID_CURR", "TARGET"}
    test_cols = set(test_df.columns)
    return [
        col
        for col, dtype in train_df.schema.items()
        if col not in exclude_cols and col in test_cols and dtype.is_numeric()
    ]


def build_mlp_pipeline(seed: int, fold_idx: int) -> Pipeline:
    """Construct the imputation, quantile-normal scaling, and MLPClassifier pipeline."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "scaler",
                QuantileTransformer(
                    n_quantiles=1000,
                    output_distribution="normal",
                    random_state=seed,
                ),
            ),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    alpha=1e-3,
                    batch_size=512,
                    learning_rate_init=1e-3,
                    max_iter=50,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=6,
                    random_state=seed + fold_idx,
                ),
            ),
        ]
    )


def _to_clean_float_matrix(df: pl.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Convert selected numeric Polars columns to a finite-or-NaN float64 NumPy array."""
    matrix = df.select(feature_cols).to_numpy().astype(np.float64, copy=False)
    return np.where(np.isfinite(matrix), matrix, np.nan)


def train_cv_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
    x_test: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, list[float], list[int]]:
    """Train 5-fold Tabular MLP pipeline and return OOF/test preds, fold AUCs, and n_iter."""
    oof_preds = np.zeros(x_train.shape[0], dtype=np.float64)
    test_preds = np.zeros(x_test.shape[0], dtype=np.float64) if x_test is not None else None
    fold_aucs: list[float] = []
    n_iters: list[int] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        pipeline = build_mlp_pipeline(seed=seed, fold_idx=fold_idx)
        pipeline.fit(x_train[tr_idx], y_train[tr_idx])

        val_pred = pipeline.predict_proba(x_train[val_idx])[:, 1]
        oof_preds[val_idx] = val_pred
        fold_auc = float(roc_auc_score(y_train[val_idx], val_pred))
        fold_aucs.append(fold_auc)

        mlp_step = pipeline.named_steps["mlp"]
        n_iters.append(int(getattr(mlp_step, "n_iter_", 0)))

        if test_preds is not None and x_test is not None:
            test_preds += pipeline.predict_proba(x_test)[:, 1] / len(splits)

    return oof_preds, test_preds, fold_aucs, n_iters


def run_pipeline(
    run_name: str = "mlp_oof_v3",
    seed: int = 42,
    train_path: Path = DEFAULT_TRAIN_PATH,
    test_path: Path = DEFAULT_TEST_PATH,
    oof_path: Path = DEFAULT_OOF_PATH,
    sub_path: Path = DEFAULT_SUB_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Execute 5-fold Tabular MLP training, MLflow logging, and artifact export."""
    start_time = time.perf_counter()

    train_df = pl.read_parquet(train_path)
    test_df = pl.read_parquet(test_path)

    feature_cols = select_numeric_features(train_df, test_df)
    x_train = _to_clean_float_matrix(train_df, feature_cols)
    x_test = _to_clean_float_matrix(test_df, feature_cols)
    y_train = train_df["TARGET"].to_numpy().astype(np.int32)

    cv_config = CVConfig(strategy="stratified_kfold", n_splits=5, random_state=seed)
    splits = get_cv_splits(train_df, target_col="TARGET", config=cv_config)

    oof_preds, test_preds, fold_aucs, n_iters = train_cv_mlp(
        x_train=x_train,
        y_train=y_train,
        splits=splits,
        seed=seed,
        x_test=x_test,
    )
    assert test_preds is not None

    mlp_oof_roc_auc = float(roc_auc_score(y_train, oof_preds))
    fold_std = float(np.std(fold_aucs))
    elapsed_seconds = float(time.perf_counter() - start_time)

    oof_path.parent.mkdir(parents=True, exist_ok=True)
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with init_mlflow_run(
        run_name=run_name,
        tags={"model_family": "mlp", "architecture": "tabular_mlp", "dataset": "fe_v3"},
    ):
        train_meta = log_dataset_version(train_df, train_path, "train_fe_v3")
        test_meta = log_dataset_version(test_df, test_path, "test_fe_v3")

        oof_df = pl.DataFrame(
            {
                "SK_ID_CURR": train_df["SK_ID_CURR"],
                "TARGET": train_df["TARGET"],
                "pred_mlp": oof_preds.astype(np.float64),
            }
        )
        oof_df.write_parquet(oof_path)

        sub_df = pl.DataFrame(
            {
                "SK_ID_CURR": test_df["SK_ID_CURR"],
                "pred_mlp": test_preds.astype(np.float64),
            }
        )
        sub_df.write_parquet(sub_path)

        mlflow.log_params(
            {
                "seed": seed,
                "n_features": len(feature_cols),
                "imputer_strategy": "median",
                "scaler": "QuantileTransformer(n_quantiles=1000, output_distribution='normal')",
                "hidden_layer_sizes": "(128, 64)",
                "activation": "relu",
                "alpha": 1e-3,
                "batch_size": 512,
                "learning_rate_init": 1e-3,
                "max_iter": 50,
                "early_stopping": True,
                "validation_fraction": 0.1,
                "n_iter_no_change": 6,
            }
        )
        mlflow.log_metric("mlp_oof_roc_auc", mlp_oof_roc_auc)
        mlflow.log_metric("fold_std", fold_std)
        mlflow.log_metric("elapsed_seconds", elapsed_seconds)
        for fold_idx, fold_auc in enumerate(fold_aucs):
            mlflow.log_metric(f"fold_{fold_idx}_roc_auc", fold_auc)

        report_payload: dict[str, Any] = {
            "model_family": "mlp",
            "run_name": run_name,
            "seed": seed,
            "n_features": len(feature_cols),
            "pipeline_config": {
                "imputer": {"strategy": "median"},
                "scaler": {
                    "type": "QuantileTransformer",
                    "n_quantiles": 1000,
                    "output_distribution": "normal",
                    "random_state": seed,
                },
                "mlp": {
                    "hidden_layer_sizes": [128, 64],
                    "activation": "relu",
                    "alpha": 1e-3,
                    "batch_size": 512,
                    "learning_rate_init": 1e-3,
                    "max_iter": 50,
                    "early_stopping": True,
                    "validation_fraction": 0.1,
                    "n_iter_no_change": 6,
                },
            },
            "mlp_oof_roc_auc": mlp_oof_roc_auc,
            "fold_roc_aucs": fold_aucs,
            "fold_std": fold_std,
            "n_iters": n_iters,
            "elapsed_seconds": elapsed_seconds,
            "datasets": {
                "train_fe_v3": train_meta,
                "test_fe_v3": test_meta,
            },
            "outputs": {
                "oof_parquet": str(oof_path),
                "test_parquet": str(sub_path),
            },
        }
        write_and_log_artifact(
            content=json.dumps(report_payload, indent=2),
            output_path=report_path,
            artifact_subdir="reports",
        )

    return report_payload


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    report = run_pipeline(
        run_name=args.run_name,
        seed=args.seed,
    )
    print(
        f"Tabular MLP finished: mlp_oof_roc_auc={report['mlp_oof_roc_auc']:.6f}, "
        f"fold_std={report['fold_std']:.6f}, elapsed={report['elapsed_seconds']:.1f}s"
    )


if __name__ == "__main__":
    main()
