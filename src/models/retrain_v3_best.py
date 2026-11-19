"""Retrain best v2 Optuna hyperparameters on v3 features for LightGBM, XGBoost, and CatBoost."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import lightgbm as lgb
import mlflow
import numpy as np
import polars as pl
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

from src.models.train_catboost_optuna import prepare_catboost_matrices
from src.utils.mlflow_tracking import (
    init_mlflow_run,
    log_dataset_version,
    log_existing_file_artifact,
    write_and_log_artifact,
)
from src.validation import CVConfig, encode_polars_for_lgbm, get_cv_splits

DEFAULT_TRAIN_PATH = Path("data/processed/train_fe_v3.parquet")
DEFAULT_TEST_PATH = Path("data/processed/test_fe_v3.parquet")


@dataclass(frozen=True)
class FamilyConfig:
    """File paths and prediction column configuration for a model family."""

    optuna_report_path: Path
    oof_path: Path
    test_path: Path
    report_path: Path
    pred_col: str


FAMILY_CONFIGS: dict[str, FamilyConfig] = {
    "lightgbm": FamilyConfig(
        optuna_report_path=Path("reports/models/lgbm_optuna.json"),
        oof_path=Path("output/oof_lgbm_v3.parquet"),
        test_path=Path("output/test_lgbm_v3.parquet"),
        report_path=Path("reports/models/lgbm_v3.json"),
        pred_col="pred_lgbm",
    ),
    "xgboost": FamilyConfig(
        optuna_report_path=Path("reports/models/xgb_optuna.json"),
        oof_path=Path("output/oof_xgb_v3.parquet"),
        test_path=Path("output/test_xgb_v3.parquet"),
        report_path=Path("reports/models/xgb_v3.json"),
        pred_col="pred_xgb",
    ),
    "catboost": FamilyConfig(
        optuna_report_path=Path("reports/models/catboost_optuna.json"),
        oof_path=Path("output/oof_catboost_v3.parquet"),
        test_path=Path("output/test_catboost_v3.parquet"),
        report_path=Path("reports/models/catboost_v3.json"),
        pred_col="pred_catboost",
    ),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for v3 retraining."""
    parser = argparse.ArgumentParser(
        description="Retrain best Optuna hyperparameters from v2 on v3 features."
    )
    parser.add_argument(
        "--family",
        type=str,
        required=True,
        choices=["lightgbm", "xgboost", "catboost"],
        help="Model family to retrain.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="MLflow run name (default: <family>_v3_best).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for CV splits and models.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of StratifiedKFold splits.",
    )
    return parser.parse_args(argv)


def load_optuna_best(optuna_report_path: Path) -> tuple[dict[str, Any], float]:
    """Load best_params and v2 oof_roc_auc from an Optuna JSON report."""
    payload = json.loads(optuna_report_path.read_text(encoding="utf-8"))
    best_params = dict(payload["best_params"])
    v2_oof_auc = float(payload["oof_roc_auc"])
    return best_params, v2_oof_auc


def _train_lightgbm_cv(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    feature_cols: list[str],
    y_train: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    best_params: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[float], list[int]]:
    """Train 5-fold LightGBM with best_params on encoded Polars matrices."""
    x_train, x_test, feature_names, categorical_indices = encode_polars_for_lgbm(
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
    )
    assert x_test is not None

    n_splits = len(splits)
    oof_preds = np.zeros(x_train.shape[0], dtype=np.float64)
    test_preds = np.zeros(x_test.shape[0], dtype=np.float64)
    fold_aucs: list[float] = []
    best_iterations: list[int] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        model = lgb.LGBMClassifier(
            n_estimators=4000,
            learning_rate=0.02,
            random_state=seed + fold_idx,
            n_jobs=4,
            verbose=-1,
            **best_params,
        )
        fit_kwargs: dict[str, Any] = {
            "eval_set": [(x_train[val_idx], y_train[val_idx])],
            "eval_metric": "auc",
            "callbacks": [lgb.early_stopping(150, verbose=False)],
            "feature_name": feature_names,
        }
        if categorical_indices:
            fit_kwargs["categorical_feature"] = categorical_indices

        model.fit(x_train[tr_idx], y_train[tr_idx], **fit_kwargs)

        val_preds = model.predict_proba(x_train[val_idx])[:, 1]
        oof_preds[val_idx] = val_preds
        fold_auc = float(roc_auc_score(y_train[val_idx], val_preds))
        fold_aucs.append(fold_auc)
        best_iterations.append(int(model.best_iteration_ or 4000))
        test_preds += model.predict_proba(x_test)[:, 1] / n_splits

    return oof_preds, test_preds, fold_aucs, best_iterations


def _train_xgboost_cv(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    feature_cols: list[str],
    y_train: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    best_params: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[float], list[int]]:
    """Train 5-fold XGBoost with best_params on encoded Polars matrices."""
    x_train, x_test, _, _ = encode_polars_for_lgbm(
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
    )
    assert x_test is not None

    n_splits = len(splits)
    oof_preds = np.zeros(x_train.shape[0], dtype=np.float64)
    test_preds = np.zeros(x_test.shape[0], dtype=np.float64)
    fold_aucs: list[float] = []
    best_iterations: list[int] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        model = xgb.XGBClassifier(
            tree_method="hist",
            eval_metric="auc",
            n_jobs=4,
            learning_rate=0.02,
            n_estimators=3500,
            early_stopping_rounds=120,
            random_state=seed + fold_idx,
            verbosity=0,
            **best_params,
        )
        model.fit(
            x_train[tr_idx],
            y_train[tr_idx],
            eval_set=[(x_train[val_idx], y_train[val_idx])],
            verbose=False,
        )

        val_preds = model.predict_proba(x_train[val_idx])[:, 1]
        oof_preds[val_idx] = val_preds
        fold_auc = float(roc_auc_score(y_train[val_idx], val_preds))
        fold_aucs.append(fold_auc)
        best_iterations.append(int(getattr(model, "best_iteration", 3499)))
        test_preds += model.predict_proba(x_test)[:, 1] / n_splits

    return oof_preds, test_preds, fold_aucs, best_iterations


def _train_catboost_cv(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    y_train: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    best_params: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[float], list[int]]:
    """Train 5-fold CatBoost with best_params using Pool and native categoricals."""
    x_train, x_test, _, cat_indices = prepare_catboost_matrices(
        train_df=train_df,
        test_df=test_df,
    )
    assert x_test is not None

    n_splits = len(splits)
    oof_preds = np.zeros(x_train.shape[0], dtype=np.float64)
    test_preds = np.zeros(x_test.shape[0], dtype=np.float64)
    fold_aucs: list[float] = []
    best_iterations: list[int] = []

    test_pool = Pool(x_test, cat_features=cat_indices)

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        tr_pool = Pool(x_train[tr_idx], y_train[tr_idx], cat_features=cat_indices)
        val_pool = Pool(x_train[val_idx], y_train[val_idx], cat_features=cat_indices)

        model = CatBoostClassifier(
            iterations=3500,
            learning_rate=0.03,
            early_stopping_rounds=120,
            eval_metric="AUC",
            thread_count=4,
            random_seed=seed + fold_idx,
            verbose=500,
            **best_params,
        )
        model.fit(tr_pool, eval_set=val_pool, use_best_model=True)

        val_preds = model.predict_proba(val_pool)[:, 1]
        oof_preds[val_idx] = val_preds
        fold_auc = float(roc_auc_score(y_train[val_idx], val_preds))
        fold_aucs.append(fold_auc)
        best_iterations.append(int(model.get_best_iteration()))
        test_preds += model.predict_proba(test_pool)[:, 1] / n_splits

    return oof_preds, test_preds, fold_aucs, best_iterations


def run_retrain(
    family: str,
    run_name: str | None = None,
    seed: int = 42,
    n_splits: int = 5,
    train_path: Path = DEFAULT_TRAIN_PATH,
    test_path: Path = DEFAULT_TEST_PATH,
) -> dict[str, Any]:
    """Retrain a model family on v3 features using its best v2 Optuna parameters."""
    if family not in FAMILY_CONFIGS:
        raise ValueError(f"Unsupported model family: {family}")

    cfg = FAMILY_CONFIGS[family]
    resolved_run_name = run_name or f"{family}_v3_best"

    train_df = pl.read_parquet(train_path)
    test_df = pl.read_parquet(test_path)
    y_train = train_df["TARGET"].to_numpy().astype(np.int32)

    excluded = {"SK_ID_CURR", "TARGET"}
    feature_cols = [col for col in train_df.columns if col not in excluded]

    cv_config = CVConfig(
        strategy="stratified_kfold",
        n_splits=n_splits,
        random_state=seed,
    )
    splits = get_cv_splits(train_df, target_col="TARGET", config=cv_config)

    best_params, v2_oof_auc = load_optuna_best(cfg.optuna_report_path)

    if family == "lightgbm":
        oof_preds, test_preds, fold_aucs, best_iterations = _train_lightgbm_cv(
            train_df=train_df,
            test_df=test_df,
            feature_cols=feature_cols,
            y_train=y_train,
            splits=splits,
            best_params=best_params,
            seed=seed,
        )
    elif family == "xgboost":
        oof_preds, test_preds, fold_aucs, best_iterations = _train_xgboost_cv(
            train_df=train_df,
            test_df=test_df,
            feature_cols=feature_cols,
            y_train=y_train,
            splits=splits,
            best_params=best_params,
            seed=seed,
        )
    else:
        oof_preds, test_preds, fold_aucs, best_iterations = _train_catboost_cv(
            train_df=train_df,
            test_df=test_df,
            y_train=y_train,
            splits=splits,
            best_params=best_params,
            seed=seed,
        )

    oof_roc_auc = float(roc_auc_score(y_train, oof_preds))
    mean_fold_roc_auc = float(np.mean(fold_aucs))
    std_fold_roc_auc = float(np.std(fold_aucs))
    delta_vs_v2 = oof_roc_auc - v2_oof_auc

    cfg.oof_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.test_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)

    oof_df = pl.DataFrame(
        {
            "SK_ID_CURR": train_df["SK_ID_CURR"],
            "TARGET": train_df["TARGET"],
            cfg.pred_col: oof_preds,
        }
    )
    test_out_df = pl.DataFrame(
        {
            "SK_ID_CURR": test_df["SK_ID_CURR"],
            cfg.pred_col: test_preds,
        }
    )
    oof_df.write_parquet(cfg.oof_path)
    test_out_df.write_parquet(cfg.test_path)

    with init_mlflow_run(
        run_name=resolved_run_name,
        tags={"model_family": family, "features": "v3", "stage": "retrain_v3_best"},
    ):
        train_meta = log_dataset_version(train_df, train_path, "train_fe_v3")
        test_meta = log_dataset_version(test_df, test_path, "test_fe_v3")

        mlflow.log_params(
            {
                **{f"best_{k}": v for k, v in best_params.items()},
                "model_family": family,
                "n_splits": n_splits,
                "seed": seed,
                "feature_count": len(feature_cols),
            }
        )

        metrics_to_log: dict[str, float] = {
            "oof_roc_auc": oof_roc_auc,
            "mean_fold_roc_auc": mean_fold_roc_auc,
            "std_fold_roc_auc": std_fold_roc_auc,
            "v2_optuna_oof_roc_auc": v2_oof_auc,
            "delta_vs_v2_optuna": delta_vs_v2,
        }
        for fold_idx, fold_auc in enumerate(fold_aucs):
            metrics_to_log[f"fold_{fold_idx}_roc_auc"] = fold_auc
        mlflow.log_metrics(metrics_to_log)

        log_existing_file_artifact(cfg.oof_path, artifact_subdir="predictions")
        log_existing_file_artifact(cfg.test_path, artifact_subdir="predictions")

        report_payload: dict[str, Any] = {
            "run_name": resolved_run_name,
            "model_family": family,
            "n_splits": n_splits,
            "seed": seed,
            "source_optuna_report": str(cfg.optuna_report_path),
            "datasets": {
                "train_fe_v3_path": str(train_path),
                "train_fe_v3_sha256": train_meta["train_fe_v3_sha256"],
                "train_rows": train_df.height,
                "train_cols": train_df.width,
                "test_fe_v3_path": str(test_path),
                "test_fe_v3_sha256": test_meta["test_fe_v3_sha256"],
                "test_rows": test_df.height,
                "test_cols": test_df.width,
            },
            "best_params": best_params,
            "oof_roc_auc": oof_roc_auc,
            "fold_roc_aucs": fold_aucs,
            "mean_fold_roc_auc": mean_fold_roc_auc,
            "std_fold_roc_auc": std_fold_roc_auc,
            "v2_optuna_oof_roc_auc": v2_oof_auc,
            "delta_vs_v2_optuna": delta_vs_v2,
            "best_iterations": best_iterations,
            "outputs": {
                "oof_parquet": str(cfg.oof_path),
                "test_parquet": str(cfg.test_path),
            },
        }

        write_and_log_artifact(
            content=json.dumps(report_payload, indent=2),
            output_path=cfg.report_path,
            artifact_subdir="reports",
        )

    return report_payload


def main() -> None:
    """CLI entry point for v3 retraining."""
    args = parse_args()
    report = run_retrain(
        family=args.family,
        run_name=args.run_name,
        seed=args.seed,
        n_splits=args.n_splits,
    )
    print(
        f"[{report['model_family']}] OOF ROC-AUC={report['oof_roc_auc']:.6f} "
        f"(delta vs v2={report['delta_vs_v2_optuna']:+.6f})"
    )


if __name__ == "__main__":
    main()
