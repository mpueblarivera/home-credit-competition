"""Optuna hyperparameter tuning and 5-fold CV training for CatBoost using Polars and NumPy."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
import numpy as np
import optuna
import polars as pl
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

from src.utils.mlflow_tracking import (
    init_mlflow_run,
    log_dataset_version,
    log_existing_file_artifact,
    write_and_log_artifact,
)
from src.validation import CVConfig, get_cv_splits

DEFAULT_TRAIN_PATH = Path("data/processed/train_fe_v2.parquet")
DEFAULT_TEST_PATH = Path("data/processed/test_fe_v2.parquet")
DEFAULT_OOF_PATH = Path("output/oof_catboost_optuna.parquet")
DEFAULT_TEST_OUT_PATH = Path("output/test_catboost_optuna.parquet")
DEFAULT_REPORT_PATH = Path("reports/models/catboost_optuna.json")

CAT_DTYPES = (pl.String, pl.Utf8, pl.Categorical)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for CatBoost Optuna tuning and training."""
    parser = argparse.ArgumentParser(
        description="Tune and train 5-fold CatBoostClassifier on train_fe_v2."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="catboost_optuna_v2",
        help="MLflow run name.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=25,
        help="Number of Optuna optimization trials.",
    )
    parser.add_argument(
        "--tune-folds",
        type=int,
        default=1,
        help="Number of CV folds evaluated per Optuna trial (1..5).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of StratifiedKFold splits.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for CV splits, Optuna sampler, and CatBoost.",
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=DEFAULT_TRAIN_PATH,
        help="Path to train_fe_v2 parquet.",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=DEFAULT_TEST_PATH,
        help="Path to test_fe_v2 parquet.",
    )
    parser.add_argument(
        "--oof-path",
        type=Path,
        default=DEFAULT_OOF_PATH,
        help="Output path for OOF predictions parquet.",
    )
    parser.add_argument(
        "--test-out-path",
        type=Path,
        default=DEFAULT_TEST_OUT_PATH,
        help="Output path for test predictions parquet.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output path for JSON summary report.",
    )
    return parser.parse_args(argv)


def prepare_catboost_matrices(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame | None = None,
    target_col: str = "TARGET",
    id_col: str = "SK_ID_CURR",
) -> tuple[np.ndarray, np.ndarray | None, list[str], list[int]]:
    """Convert Polars DataFrames to NumPy matrices and categorical feature indices for CatBoost."""
    excluded = {id_col, target_col}
    feature_cols = [col for col in train_df.columns if col not in excluded]
    if not feature_cols:
        raise ValueError("No feature columns found in train_df.")

    if test_df is not None:
        missing_in_test = [col for col in feature_cols if col not in test_df.columns]
        if missing_in_test:
            raise ValueError(f"Missing feature columns in test_df: {missing_in_test[:5]}")

    cat_cols = [col for col in feature_cols if train_df.schema[col] in CAT_DTYPES]
    cat_set = set(cat_cols)
    cat_indices = [idx for idx, col in enumerate(feature_cols) if col in cat_set]

    exprs = [
        (
            pl.col(col).cast(pl.String).fill_null("__MISSING__").alias(col)
            if col in cat_set
            else pl.col(col).cast(pl.Float32).alias(col)
        )
        for col in feature_cols
    ]

    x_train = train_df.select(exprs).to_numpy()
    x_test = test_df.select(exprs).to_numpy() if test_df is not None else None
    return x_train, x_test, feature_cols, cat_indices


def tune_catboost_hyperparameters(
    x_train: np.ndarray,
    y_train: np.ndarray,
    cat_indices: list[int],
    splits: list[tuple[np.ndarray, np.ndarray]],
    n_trials: int = 25,
    tune_folds: int = 1,
    seed: int = 42,
) -> tuple[dict[str, Any], float, int]:
    """Run Optuna TPE study to tune CatBoost hyperparameters."""
    if not 1 <= tune_folds <= len(splits):
        raise ValueError(f"tune_folds must be in [1, {len(splits)}], got {tune_folds}")

    tuning_pools: list[tuple[Pool, Pool, np.ndarray]] = []
    for tr_idx, val_idx in splits[:tune_folds]:
        tr_pool = Pool(x_train[tr_idx], y_train[tr_idx], cat_features=cat_indices)
        val_pool = Pool(x_train[val_idx], y_train[val_idx], cat_features=cat_indices)
        tuning_pools.append((tr_pool, val_pool, y_train[val_idx]))

    def objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0),
            "random_strength": trial.suggest_float("random_strength", 0.1, 5.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 2.0),
            "rsm": trial.suggest_float("rsm", 0.6, 1.0),
        }

        fold_aucs: list[float] = []
        for fold_idx, (tr_pool, val_pool, y_val) in enumerate(tuning_pools):
            model = CatBoostClassifier(
                iterations=1200,
                learning_rate=0.06,
                early_stopping_rounds=80,
                eval_metric="AUC",
                thread_count=4,
                border_count=128,
                one_hot_max_size=25,
                max_ctr_complexity=1,
                random_seed=seed + fold_idx,
                verbose=0,
                **params,
            )
            model.fit(tr_pool, eval_set=val_pool, use_best_model=True)
            val_preds = model.predict_proba(val_pool)[:, 1]
            fold_aucs.append(float(roc_auc_score(y_val, val_preds)))

        return float(np.mean(fold_aucs))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials)

    best_params = dict(study.best_params)
    best_value = float(study.best_value)
    best_trial_number = int(study.best_trial.number)
    return best_params, best_value, best_trial_number


def train_final_catboost_cv(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    cat_indices: list[int],
    splits: list[tuple[np.ndarray, np.ndarray]],
    best_params: dict[str, Any],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[float], list[int]]:
    """Train final CatBoost models on all CV folds and return OOF/test predictions."""
    oof_preds = np.zeros(x_train.shape[0], dtype=np.float64)
    test_preds = np.zeros(x_test.shape[0], dtype=np.float64)
    fold_aucs: list[float] = []
    fold_best_iters: list[int] = []

    test_pool = Pool(x_test, cat_features=cat_indices)
    n_splits = len(splits)

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        tr_pool = Pool(x_train[tr_idx], y_train[tr_idx], cat_features=cat_indices)
        val_pool = Pool(x_train[val_idx], y_train[val_idx], cat_features=cat_indices)

        model = CatBoostClassifier(
            iterations=3500,
            learning_rate=0.03,
            early_stopping_rounds=120,
            eval_metric="AUC",
            thread_count=4,
            border_count=128,
            one_hot_max_size=25,
            max_ctr_complexity=1,
            random_seed=seed + fold_idx,
            verbose=500,
            **best_params,
        )
        model.fit(tr_pool, eval_set=val_pool, use_best_model=True)

        val_preds = model.predict_proba(val_pool)[:, 1]
        oof_preds[val_idx] = val_preds
        fold_auc = float(roc_auc_score(y_train[val_idx], val_preds))
        fold_aucs.append(fold_auc)
        fold_best_iters.append(int(model.get_best_iteration()))

        test_preds += model.predict_proba(test_pool)[:, 1] / n_splits
        print(
            f"[CatBoost Fold {fold_idx}] AUC={fold_auc:.6f}, "
            f"best_iter={fold_best_iters[-1]}"
        )

    return oof_preds, test_preds, fold_aucs, fold_best_iters


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute end-to-end CatBoost Optuna tuning, 5-fold training, and MLflow logging."""
    train_df = pl.read_parquet(args.train_path)
    test_df = pl.read_parquet(args.test_path)

    cv_config = CVConfig(
        strategy="stratified_kfold",
        n_splits=args.n_splits,
        random_state=args.seed,
    )
    splits = get_cv_splits(train_df, target_col="TARGET", config=cv_config)

    x_train, x_test, feature_cols, cat_indices = prepare_catboost_matrices(
        train_df=train_df,
        test_df=test_df,
    )
    assert x_test is not None
    y_train = train_df["TARGET"].to_numpy().astype(np.int32)
    cat_feature_names = [feature_cols[idx] for idx in cat_indices]

    print(
        f"Loaded train={train_df.shape}, test={test_df.shape}, "
        f"features={len(feature_cols)}, cat_features={len(cat_indices)}"
    )

    best_params, best_tune_auc, best_trial_number = tune_catboost_hyperparameters(
        x_train=x_train,
        y_train=y_train,
        cat_indices=cat_indices,
        splits=splits,
        n_trials=args.n_trials,
        tune_folds=args.tune_folds,
        seed=args.seed,
    )
    print(
        f"Optuna tuning complete: best_trial={best_trial_number}, "
        f"best_tune_auc={best_tune_auc:.6f}, best_params={best_params}"
    )

    oof_preds, test_preds, fold_aucs, fold_best_iters = train_final_catboost_cv(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        cat_indices=cat_indices,
        splits=splits,
        best_params=best_params,
        seed=args.seed,
    )
    oof_roc_auc = float(roc_auc_score(y_train, oof_preds))
    print(f"Final 5-fold OOF ROC-AUC: {oof_roc_auc:.6f}")

    args.oof_path.parent.mkdir(parents=True, exist_ok=True)
    oof_df = pl.DataFrame(
        {
            "SK_ID_CURR": train_df["SK_ID_CURR"],
            "TARGET": train_df["TARGET"],
            "pred_catboost": oof_preds,
        }
    )
    oof_df.write_parquet(args.oof_path)

    args.test_out_path.parent.mkdir(parents=True, exist_ok=True)
    test_out_df = pl.DataFrame(
        {
            "SK_ID_CURR": test_df["SK_ID_CURR"],
            "pred_catboost": test_preds,
        }
    )
    test_out_df.write_parquet(args.test_out_path)

    with init_mlflow_run(
        run_name=args.run_name,
        tags={"model_family": "catboost", "stage": "tuning_cv"},
    ):
        train_meta = log_dataset_version(train_df, args.train_path, "train_fe_v2")
        test_meta = log_dataset_version(test_df, args.test_path, "test_fe_v2")

        mlflow.log_params(
            {
                "model_family": "catboost",
                "n_trials": args.n_trials,
                "tune_folds": args.tune_folds,
                "n_splits": args.n_splits,
                "seed": args.seed,
                "final_iterations": 3500,
                "final_learning_rate": 0.03,
                "final_early_stopping_rounds": 120,
                **{f"best_{k}": v for k, v in best_params.items()},
            }
        )
        mlflow.log_metric("oof_roc_auc", oof_roc_auc)
        mlflow.log_metric("best_tune_auc", best_tune_auc)
        mlflow.log_metric("mean_fold_roc_auc", float(np.mean(fold_aucs)))
        for idx, auc in enumerate(fold_aucs):
            mlflow.log_metric(f"fold_{idx}_roc_auc", auc)

        log_existing_file_artifact(args.oof_path, artifact_subdir="predictions")
        log_existing_file_artifact(args.test_out_path, artifact_subdir="predictions")

        report_payload: dict[str, Any] = {
            "run_name": args.run_name,
            "model_family": "catboost",
            "n_trials": args.n_trials,
            "tune_folds": args.tune_folds,
            "n_splits": args.n_splits,
            "seed": args.seed,
            "train_sha256": train_meta["train_fe_v2_sha256"],
            "test_sha256": test_meta["test_fe_v2_sha256"],
            "n_train_rows": train_df.height,
            "n_test_rows": test_df.height,
            "n_features": len(feature_cols),
            "n_categorical_features": len(cat_indices),
            "categorical_features": cat_feature_names,
            "best_trial_number": best_trial_number,
            "best_tune_auc": best_tune_auc,
            "best_params": best_params,
            "oof_roc_auc": oof_roc_auc,
            "mean_fold_roc_auc": float(np.mean(fold_aucs)),
            "fold_roc_aucs": fold_aucs,
            "fold_best_iterations": fold_best_iters,
            "oof_path": str(args.oof_path),
            "test_path": str(args.test_out_path),
        }
        write_and_log_artifact(
            json.dumps(report_payload, indent=2),
            args.report_path,
            artifact_subdir="reports",
        )

    return report_payload


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
