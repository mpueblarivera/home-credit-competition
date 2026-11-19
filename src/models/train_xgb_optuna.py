"""XGBoost Optuna hyperparameter tuning and 5-fold CV training pipeline using Polars & NumPy."""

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
import optuna
import polars as pl
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from src.utils.mlflow_tracking import (
    init_mlflow_run,
    log_dataset_version,
    write_and_log_artifact,
)
from src.validation import (
    CVConfig,
    encode_polars_for_lgbm,
    get_cv_splits,
)

DEFAULT_TRAIN_PATH = Path("data/processed/train_fe_v2.parquet")
DEFAULT_TEST_PATH = Path("data/processed/test_fe_v2.parquet")
DEFAULT_OOF_PATH = Path("output/oof_xgb_optuna.parquet")
DEFAULT_SUB_PATH = Path("output/test_xgb_optuna.parquet")
DEFAULT_REPORT_PATH = Path("reports/models/xgb_optuna.json")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for XGBoost Optuna training."""
    parser = argparse.ArgumentParser(description="Train 5-fold XGBoost with Optuna tuning.")
    parser.add_argument(
        "--run-name",
        type=str,
        default="xgb_optuna_v2",
        help="MLflow run name.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=25,
        help="Number of Optuna TPE trials.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for CV splits, Optuna sampler, and XGBoost.",
    )
    return parser.parse_args()


def _suggest_xgb_params(trial: optuna.Trial) -> dict[str, Any]:
    """Sample XGBoost hyperparameters within the search space."""
    return {
        "max_depth": trial.suggest_int("max_depth", 4, 8),
        "min_child_weight": trial.suggest_int("min_child_weight", 10, 120),
        "subsample": trial.suggest_float("subsample", 0.6, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
    }


def _train_cv_xgb(
    x_train: np.ndarray,
    y_train: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    params: dict[str, Any],
    learning_rate: float,
    n_estimators: int,
    early_stopping_rounds: int,
    seed: int,
    x_test: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, list[float], list[int]]:
    """Train 5-fold XGBClassifier and return OOF preds, test preds, fold AUCs, and best iters."""
    oof_preds = np.zeros(x_train.shape[0], dtype=np.float64)
    test_preds = np.zeros(x_test.shape[0], dtype=np.float64) if x_test is not None else None
    fold_aucs: list[float] = []
    best_iterations: list[int] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        model = xgb.XGBClassifier(
            tree_method="hist",
            eval_metric="auc",
            n_jobs=4,
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            early_stopping_rounds=early_stopping_rounds,
            random_state=seed + fold_idx,
            verbosity=0,
            **params,
        )
        model.fit(
            x_train[tr_idx],
            y_train[tr_idx],
            eval_set=[(x_train[val_idx], y_train[val_idx])],
            verbose=False,
        )

        val_pred = model.predict_proba(x_train[val_idx])[:, 1]
        oof_preds[val_idx] = val_pred
        fold_auc = float(roc_auc_score(y_train[val_idx], val_pred))
        fold_aucs.append(fold_auc)
        best_iter = int(getattr(model, "best_iteration", n_estimators - 1))
        best_iterations.append(best_iter)

        if test_preds is not None and x_test is not None:
            test_preds += model.predict_proba(x_test)[:, 1] / len(splits)

    return oof_preds, test_preds, fold_aucs, best_iterations


def run_pipeline(
    run_name: str = "xgb_optuna_v2",
    n_trials: int = 25,
    seed: int = 42,
    train_path: Path = DEFAULT_TRAIN_PATH,
    test_path: Path = DEFAULT_TEST_PATH,
    oof_path: Path = DEFAULT_OOF_PATH,
    sub_path: Path = DEFAULT_SUB_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Execute Optuna tuning, final 5-fold XGBoost training, MLflow logging, and artifact export."""
    start_time = time.perf_counter()

    train_df = pl.read_parquet(train_path)
    test_df = pl.read_parquet(test_path)

    exclude_cols = {"SK_ID_CURR", "TARGET"}
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]

    x_train, x_test, _, _ = encode_polars_for_lgbm(
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
    )
    y_train = train_df["TARGET"].to_numpy().astype(np.int32)

    cv_config = CVConfig(strategy="stratified_kfold", n_splits=5, random_state=seed)
    splits = get_cv_splits(train_df, target_col="TARGET", config=cv_config)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_xgb_params(trial)
        oof_preds, _, _, _ = _train_cv_xgb(
            x_train=x_train,
            y_train=y_train,
            splits=splits,
            params=params,
            learning_rate=0.05,
            n_estimators=1500,
            early_stopping_rounds=80,
            seed=seed,
            x_test=None,
        )
        return float(roc_auc_score(y_train, oof_preds))

    study.optimize(objective, n_trials=n_trials)
    best_params = dict(study.best_params)

    oof_preds, test_preds, fold_aucs, best_iterations = _train_cv_xgb(
        x_train=x_train,
        y_train=y_train,
        splits=splits,
        params=best_params,
        learning_rate=0.02,
        n_estimators=3500,
        early_stopping_rounds=120,
        seed=seed,
        x_test=x_test,
    )
    assert test_preds is not None

    oof_roc_auc = float(roc_auc_score(y_train, oof_preds))
    fold_std = float(np.std(fold_aucs))
    elapsed_seconds = float(time.perf_counter() - start_time)

    oof_path.parent.mkdir(parents=True, exist_ok=True)
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    oof_df = pl.DataFrame(
        {
            "SK_ID_CURR": train_df["SK_ID_CURR"],
            "TARGET": train_df["TARGET"],
            "pred_xgb": oof_preds.astype(np.float64),
        }
    )
    oof_df.write_parquet(oof_path)

    sub_df = pl.DataFrame(
        {
            "SK_ID_CURR": test_df["SK_ID_CURR"],
            "pred_xgb": test_preds.astype(np.float64),
        }
    )
    sub_df.write_parquet(sub_path)

    with init_mlflow_run(
        run_name=run_name,
        tags={"model_family": "xgboost", "tuner": "optuna", "dataset": "fe_v2"},
    ):
        train_meta = log_dataset_version(train_df, train_path, "train_fe_v2")
        test_meta = log_dataset_version(test_df, test_path, "test_fe_v2")

        mlflow.log_params(
            {
                **best_params,
                "n_trials": n_trials,
                "seed": seed,
                "n_features": len(feature_cols),
                "final_learning_rate": 0.02,
                "final_n_estimators": 3500,
                "final_early_stopping_rounds": 120,
            }
        )
        mlflow.log_metric("oof_roc_auc", oof_roc_auc)
        mlflow.log_metric("fold_std", fold_std)
        mlflow.log_metric("best_trial_roc_auc", float(study.best_value))
        mlflow.log_metric("elapsed_seconds", elapsed_seconds)
        for fold_idx, fold_auc in enumerate(fold_aucs):
            mlflow.log_metric(f"fold_{fold_idx}_roc_auc", fold_auc)

        report_payload: dict[str, Any] = {
            "model_family": "xgboost",
            "run_name": run_name,
            "seed": seed,
            "n_trials": n_trials,
            "n_features": len(feature_cols),
            "best_trial_number": int(study.best_trial.number),
            "best_trial_roc_auc": float(study.best_value),
            "best_params": best_params,
            "final_training_config": {
                "tree_method": "hist",
                "eval_metric": "auc",
                "n_jobs": 4,
                "learning_rate": 0.02,
                "n_estimators": 3500,
                "early_stopping_rounds": 120,
            },
            "oof_roc_auc": oof_roc_auc,
            "fold_roc_aucs": fold_aucs,
            "fold_std": fold_std,
            "best_iterations": best_iterations,
            "elapsed_seconds": elapsed_seconds,
            "datasets": {
                "train_fe_v2": train_meta,
                "test_fe_v2": test_meta,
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
        n_trials=args.n_trials,
        seed=args.seed,
    )
    print(
        f"XGBoost Optuna finished: oof_roc_auc={report['oof_roc_auc']:.6f}, "
        f"fold_std={report['fold_std']:.6f}, elapsed={report['elapsed_seconds']:.1f}s"
    )


if __name__ == "__main__":
    main()
