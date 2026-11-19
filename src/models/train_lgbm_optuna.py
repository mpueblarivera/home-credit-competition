"""Optuna hyperparameter tuning and 5-fold CV training for LightGBM on v2 features."""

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
import optuna
import polars as pl
from sklearn.metrics import roc_auc_score

from src.utils.mlflow_tracking import (
    init_mlflow_run,
    log_dataset_version,
    log_existing_file_artifact,
    write_and_log_artifact,
)
from src.validation import CVConfig, encode_polars_for_lgbm, get_cv_splits

BASELINE_OOF_ROC_AUC = 0.758333


def suggest_lgbm_params(trial: optuna.Trial) -> dict[str, Any]:
    """Sample LightGBM hyperparameters from the Optuna search space."""
    return {
        "num_leaves": trial.suggest_int("num_leaves", 20, 127),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 20.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
        "max_bin": trial.suggest_int("max_bin", 127, 511),
    }


def train_lgbm_cv(
    x_train: np.ndarray,
    y_train: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    feature_names: list[str],
    categorical_indices: list[int],
    params: dict[str, Any],
    x_test: np.ndarray | None = None,
    learning_rate: float = 0.05,
    n_estimators: int = 2000,
    early_stopping_rounds: int = 100,
    seed: int = 42,
    n_jobs: int | None = None,
) -> dict[str, Any]:
    """Train 5-fold LightGBM with given hyperparameters and return OOF/test predictions."""
    resolved_jobs = n_jobs if n_jobs is not None else min(os.cpu_count() or 4, 8)
    n_splits = len(splits)

    oof_preds = np.zeros(x_train.shape[0], dtype=np.float64)
    test_preds = (
        np.zeros(x_test.shape[0], dtype=np.float64) if x_test is not None else None
    )
    fold_roc_aucs: list[float] = []
    best_iterations: list[int] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        fold_params: dict[str, Any] = {
            **params,
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "subsample_freq": 1,
            "random_state": seed + fold_idx,
            "n_jobs": resolved_jobs,
            "importance_type": "gain",
            "verbose": -1,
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
        best_iterations.append(int(model.best_iteration_ or n_estimators))

        if test_preds is not None and x_test is not None:
            test_preds += model.predict_proba(x_test)[:, 1] / n_splits

    oof_roc_auc = float(roc_auc_score(y_train, oof_preds))
    return {
        "oof_preds": oof_preds,
        "test_preds": test_preds,
        "oof_roc_auc": oof_roc_auc,
        "fold_roc_aucs": fold_roc_aucs,
        "mean_fold_roc_auc": float(np.mean(fold_roc_aucs)),
        "std_fold_roc_auc": float(np.std(fold_roc_aucs)),
        "best_iterations": best_iterations,
    }


def run_lgbm_optuna_pipeline(
    run_name: str = "lgbm_optuna_v2",
    n_trials: int = 25,
    n_splits: int = 5,
    seed: int = 42,
    train_path: str | Path = "data/processed/train_fe_v2.parquet",
    test_path: str | Path = "data/processed/test_fe_v2.parquet",
    oof_output_path: str | Path = "output/oof_lgbm_optuna.parquet",
    test_output_path: str | Path = "output/test_lgbm_optuna.parquet",
    report_path: str | Path = "reports/models/lgbm_optuna.json",
) -> dict[str, Any]:
    """Run Optuna tuning for LightGBM, retrain best config, save outputs, and log to MLflow."""
    train_pq = Path(train_path)
    test_pq = Path(test_path)
    train_df = pl.read_parquet(train_pq)
    test_df = pl.read_parquet(test_pq)

    cv_config = CVConfig(strategy="stratified_kfold", n_splits=n_splits, random_state=seed)
    splits = get_cv_splits(train_df, target_col="TARGET", config=cv_config)

    excluded = {"SK_ID_CURR", "TARGET"}
    feature_cols = [c for c in train_df.columns if c not in excluded]
    if not feature_cols:
        raise ValueError("No feature columns found in training dataset.")

    x_train, x_test, feature_names, categorical_indices = encode_polars_for_lgbm(
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
    )
    assert x_test is not None
    y_train = train_df["TARGET"].to_numpy().astype(np.int32)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )

    def objective(trial: optuna.Trial) -> float:
        trial_params = suggest_lgbm_params(trial)
        cv_res = train_lgbm_cv(
            x_train=x_train,
            y_train=y_train,
            splits=splits,
            feature_names=feature_names,
            categorical_indices=categorical_indices,
            params=trial_params,
            x_test=None,
            learning_rate=0.05,
            n_estimators=2000,
            early_stopping_rounds=100,
            seed=seed,
        )
        return float(cv_res["oof_roc_auc"])

    study.optimize(objective, n_trials=n_trials)
    best_params = dict(study.best_params)
    best_optuna_cv_auc = float(study.best_value)

    final_res = train_lgbm_cv(
        x_train=x_train,
        y_train=y_train,
        splits=splits,
        feature_names=feature_names,
        categorical_indices=categorical_indices,
        params=best_params,
        x_test=x_test,
        learning_rate=0.02,
        n_estimators=4000,
        early_stopping_rounds=150,
        seed=seed,
    )
    assert final_res["test_preds"] is not None

    oof_df = pl.DataFrame(
        {
            "SK_ID_CURR": train_df["SK_ID_CURR"],
            "TARGET": train_df["TARGET"],
            "pred_lgbm": final_res["oof_preds"],
        }
    )
    test_pred_df = pl.DataFrame(
        {
            "SK_ID_CURR": test_df["SK_ID_CURR"],
            "pred_lgbm": final_res["test_preds"],
        }
    )

    oof_out = Path(oof_output_path)
    test_out = Path(test_output_path)
    oof_out.parent.mkdir(parents=True, exist_ok=True)
    test_out.parent.mkdir(parents=True, exist_ok=True)
    oof_df.write_parquet(oof_out)
    test_pred_df.write_parquet(test_out)

    oof_roc_auc = float(final_res["oof_roc_auc"])
    fold_roc_aucs: list[float] = [float(v) for v in final_res["fold_roc_aucs"]]

    with init_mlflow_run(
        run_name=run_name,
        tags={"model_family": "lightgbm", "tuning": "optuna", "features": "v2"},
    ):
        train_meta = log_dataset_version(train_df, train_pq, "train_fe_v2")
        test_meta = log_dataset_version(test_df, test_pq, "test_fe_v2")

        mlflow.log_params(
            {
                **{f"best_{k}": v for k, v in best_params.items()},
                "tuning_learning_rate": 0.05,
                "final_learning_rate": 0.02,
                "final_n_estimators": 4000,
                "final_early_stopping_rounds": 150,
                "n_trials": n_trials,
                "n_splits": n_splits,
                "seed": seed,
                "feature_count": len(feature_names),
            }
        )

        metrics_to_log: dict[str, float] = {
            "oof_roc_auc": oof_roc_auc,
            "mean_fold_roc_auc": float(final_res["mean_fold_roc_auc"]),
            "std_fold_roc_auc": float(final_res["std_fold_roc_auc"]),
            "best_optuna_cv_auc": best_optuna_cv_auc,
            "auc_lift_vs_baseline": oof_roc_auc - BASELINE_OOF_ROC_AUC,
        }
        for fold_idx, fold_auc in enumerate(fold_roc_aucs):
            metrics_to_log[f"fold_{fold_idx}_roc_auc"] = fold_auc
        mlflow.log_metrics(metrics_to_log)

        log_existing_file_artifact(oof_out, artifact_subdir="predictions")
        log_existing_file_artifact(test_out, artifact_subdir="predictions")

        report_payload: dict[str, Any] = {
            "run_name": run_name,
            "model_family": "lightgbm",
            "n_trials": n_trials,
            "n_splits": n_splits,
            "seed": seed,
            "datasets": {
                "train_fe_v2_path": str(train_pq),
                "train_fe_v2_sha256": train_meta["train_fe_v2_sha256"],
                "train_rows": train_df.height,
                "train_cols": train_df.width,
                "test_fe_v2_path": str(test_pq),
                "test_fe_v2_sha256": test_meta["test_fe_v2_sha256"],
                "test_rows": test_df.height,
                "test_cols": test_df.width,
            },
            "tuning": {
                "sampler": "TPESampler",
                "tuning_learning_rate": 0.05,
                "tuning_n_estimators": 2000,
                "tuning_early_stopping_rounds": 100,
                "best_optuna_cv_auc": best_optuna_cv_auc,
            },
            "final_training": {
                "learning_rate": 0.02,
                "n_estimators": 4000,
                "early_stopping_rounds": 150,
                "best_iterations": final_res["best_iterations"],
            },
            "best_params": best_params,
            "oof_roc_auc": oof_roc_auc,
            "fold_roc_aucs": fold_roc_aucs,
            "mean_fold_roc_auc": float(final_res["mean_fold_roc_auc"]),
            "std_fold_roc_auc": float(final_res["std_fold_roc_auc"]),
            "baseline_oof_roc_auc": BASELINE_OOF_ROC_AUC,
            "auc_lift_vs_baseline": oof_roc_auc - BASELINE_OOF_ROC_AUC,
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
    """Parse CLI arguments for LightGBM Optuna tuning."""
    parser = argparse.ArgumentParser(
        description="Tune LightGBM with Optuna on v2 features and log to MLflow."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="lgbm_optuna_v2",
        help="MLflow run name (default: lgbm_optuna_v2).",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=25,
        help="Number of Optuna trials (default: 25).",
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
    """CLI entry point for LightGBM Optuna tuning."""
    args = parse_args(argv)
    payload = run_lgbm_optuna_pipeline(
        run_name=args.run_name,
        n_trials=args.n_trials,
        n_splits=args.n_splits,
        seed=args.seed,
    )
    print(
        f"LightGBM Optuna completed: oof_roc_auc={payload['oof_roc_auc']:.6f} "
        f"(lift vs baseline: {payload['auc_lift_vs_baseline']:+.6f})"
    )


if __name__ == "__main__":
    main()
