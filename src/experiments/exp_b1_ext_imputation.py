"""Atomic ablation B1: leakage-free OOF imputation of EXT_SOURCE_1 and EXT_SOURCE_3."""

from __future__ import annotations

import argparse
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from src.experiments.ablation_harness import (
    evaluate_ablation_candidate,
    evaluate_slice_lift,
)
from src.validation import CVConfig, encode_polars_for_lgbm, get_cv_splits

TARGET_EXT_COLS: tuple[str, ...] = ("EXT_SOURCE_1", "EXT_SOURCE_3")
EXCLUDED_PREDICTOR_SUBSTRINGS: tuple[str, ...] = (
    "EXT_SOURCE",
    "EXT_MEAN",
    "TARGET",
    "SK_ID_CURR",
    "OOF_TE",
)


def select_b1_predictors(train_df: pl.DataFrame, test_df: pl.DataFrame) -> list[str]:
    """Select predictor columns free of target leakage, OOF_TE leakage, and EXT_SOURCE leakage."""
    test_cols = set(test_df.columns)
    predictors = [
        col
        for col in train_df.columns
        if col in test_cols and not any(sub in col for sub in EXCLUDED_PREDICTOR_SUBSTRINGS)
    ]
    if not predictors:
        raise ValueError("No valid predictor columns found after leakage exclusions.")
    return predictors


def _build_b1_regressor(random_state: int) -> lgb.LGBMRegressor:
    """Create the LGBMRegressor used for out-of-fold EXT_SOURCE imputation."""
    return lgb.LGBMRegressor(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=random_state,
        n_jobs=4,
        verbose=-1,
    )


def _append_ext_imputation_columns(
    df: pl.DataFrame,
    ext_col: str,
    hat_values: np.ndarray,
) -> pl.DataFrame:
    """Append OOF_HAT, IMPUTED, and RESIDUAL columns for `ext_col` to `df`."""
    hat_col = f"{ext_col}_OOF_HAT"
    imputed_col = f"{ext_col}_IMPUTED"
    residual_col = f"{ext_col}_RESIDUAL"

    return df.with_columns(
        pl.Series(name=hat_col, values=hat_values, dtype=pl.Float64)
    ).with_columns(
        [
            pl.when(pl.col(ext_col).is_not_null())
            .then(pl.col(ext_col).cast(pl.Float64))
            .otherwise(pl.col(hat_col))
            .alias(imputed_col),
            pl.when(pl.col(ext_col).is_not_null())
            .then(pl.col(ext_col).cast(pl.Float64) - pl.col(hat_col))
            .otherwise(None)
            .cast(pl.Float64)
            .alias(residual_col),
        ]
    )


def compute_b1_features(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """Compute OOF imputed EXT_SOURCE_1/3 features and residuals without target or EXT leakage."""
    for req_col in (*TARGET_EXT_COLS, "EXT_SOURCE_2"):
        if req_col not in train_df.columns or req_col not in test_df.columns:
            raise ValueError(f"Required column '{req_col}' missing from train_df or test_df.")

    predictor_cols = select_b1_predictors(train_df=train_df, test_df=test_df)
    x_train, x_test, feature_names, categorical_indices = encode_polars_for_lgbm(
        train_df=train_df,
        test_df=test_df,
        feature_cols=predictor_cols,
    )
    assert x_test is not None

    cv_config = CVConfig(strategy="stratified_kfold", n_splits=n_splits, random_state=random_state)
    splits = get_cv_splits(train_df, target_col="TARGET", config=cv_config)

    train_out = train_df.clone()
    test_out = test_df.clone()
    added_cols: list[str] = []

    for ext_col in TARGET_EXT_COLS:
        y_ext = train_df[ext_col].cast(pl.Float64).to_numpy()
        valid_mask = ~np.isnan(y_ext)

        oof_hat = np.zeros(train_df.height, dtype=np.float64)
        test_hat = np.zeros(test_df.height, dtype=np.float64)

        for fold, (train_idx, val_idx) in enumerate(splits):
            fold_train_idx = train_idx[valid_mask[train_idx]]
            if fold_train_idx.size == 0:
                raise ValueError(f"No non-null training rows for '{ext_col}' in fold {fold}.")

            model = _build_b1_regressor(random_state=random_state + fold)
            fit_kwargs: dict[str, Any] = {"feature_name": feature_names}
            if categorical_indices:
                fit_kwargs["categorical_feature"] = categorical_indices

            model.fit(x_train[fold_train_idx], y_ext[fold_train_idx], **fit_kwargs)

            val_pred = np.clip(model.predict(x_train[val_idx]), 0.0, 1.0)
            test_pred = np.clip(model.predict(x_test), 0.0, 1.0)

            oof_hat[val_idx] = val_pred
            test_hat += test_pred / n_splits

        hat_col = f"{ext_col}_OOF_HAT"
        imputed_col = f"{ext_col}_IMPUTED"
        residual_col = f"{ext_col}_RESIDUAL"

        train_out = _append_ext_imputation_columns(train_out, ext_col=ext_col, hat_values=oof_hat)
        test_out = _append_ext_imputation_columns(test_out, ext_col=ext_col, hat_values=test_hat)

        added_cols.extend([hat_col, imputed_col, residual_col])

    mean_expr = pl.mean_horizontal(
        "EXT_SOURCE_1_IMPUTED",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3_IMPUTED",
    ).alias("EXT_SOURCE_IMPUTED_MEAN")

    train_out = train_out.with_columns(mean_expr)
    test_out = test_out.with_columns(mean_expr)
    added_cols.append("EXT_SOURCE_IMPUTED_MEAN")

    return train_out, test_out, added_cols


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the B1 ablation experiment."""
    parser = argparse.ArgumentParser(description="Run B1 EXT_SOURCE imputation ablation.")
    parser.add_argument(
        "--run-name",
        type=str,
        default="exp_b1_ext_imputation",
        help="MLflow run name for the ablation experiment.",
    )
    return parser.parse_args()


def main() -> None:
    """Load processed FE datasets, compute B1 features, and run ablation evaluation."""
    args = _parse_args()
    train_df = pl.read_parquet("data/processed/train_fe.parquet")
    test_df = pl.read_parquet("data/processed/test_fe.parquet")

    train_out, _, added_cols = compute_b1_features(train_df=train_df, test_df=test_df)

    result = evaluate_ablation_candidate(
        experiment_id="B1_ext_imputation",
        train_candidate=train_out,
        added_features=added_cols,
        run_name=args.run_name,
        output_json_path="reports/ablations/b1_ext_imputation.json",
    )

    slice_results = evaluate_slice_lift(
        train_df=train_out,
        oof_preds=result["oof_preds"],
        slice_col="EXT_SOURCE_MISSING_COUNT",
        min_count=100,
    )

    print(
        f"B1 Result: oof_roc_auc={result['oof_roc_auc']:.6f}, "
        f"delta_oof_auc={result['delta_oof_auc']:+.6f}, "
        f"verdict={result['verdict']}"
    )
    for row in slice_results:
        if row["slice_value"] == "2":
            print(
                f"Slice EXT_SOURCE_MISSING_COUNT == 2: "
                f"count={row['count']}, roc_auc={row['roc_auc']:.6f}, "
                f"positive_rate={row['positive_rate']:.6f}"
            )


if __name__ == "__main__":
    main()
