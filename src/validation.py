"""Validation architecture and adversarial validation utilities using Polars and NumPy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, RepeatedStratifiedKFold, StratifiedKFold


@dataclass
class CVConfig:
    """Configuration for cross-validation splitting strategies."""

    strategy: str = "stratified_kfold"
    n_splits: int = 5
    n_repeats: int = 2
    random_state: int = 42
    group_col: str | None = None


def get_cv_splits(
    df: pl.DataFrame,
    target_col: str = "TARGET",
    config: CVConfig | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate deterministic train/validation index splits according to CVConfig."""
    if config is None:
        config = CVConfig()

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    y = df[target_col].to_numpy()
    dummy_x = np.zeros(df.height, dtype=np.int8)

    if config.strategy == "stratified_kfold":
        splitter = StratifiedKFold(
            n_splits=config.n_splits,
            shuffle=True,
            random_state=config.random_state,
        )
        return [(np.asarray(tr), np.asarray(val)) for tr, val in splitter.split(dummy_x, y)]

    if config.strategy == "repeated_stratified_kfold":
        splitter = RepeatedStratifiedKFold(
            n_splits=config.n_splits,
            n_repeats=config.n_repeats,
            random_state=config.random_state,
        )
        return [(np.asarray(tr), np.asarray(val)) for tr, val in splitter.split(dummy_x, y)]

    if config.strategy == "group_kfold":
        if not config.group_col or config.group_col not in df.columns:
            raise ValueError(
                f"Valid 'group_col' must be specified for group_kfold (got '{config.group_col}')."
            )
        groups = df[config.group_col].to_numpy()
        splitter = GroupKFold(n_splits=config.n_splits)
        return [
            (np.asarray(tr), np.asarray(val))
            for tr, val in splitter.split(dummy_x, y, groups=groups)
        ]

    raise ValueError(f"Unsupported CV strategy: '{config.strategy}'.")


def assign_folds(
    df: pl.DataFrame,
    target_col: str = "TARGET",
    n_splits: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Return an int32 array of fold assignments (0..n_splits-1) using StratifiedKFold."""
    config = CVConfig(
        strategy="stratified_kfold",
        n_splits=n_splits,
        random_state=random_state,
    )
    splits = get_cv_splits(df, target_col=target_col, config=config)
    folds = np.full(df.height, -1, dtype=np.int32)
    for fold_idx, (_, val_idx) in enumerate(splits):
        folds[val_idx] = fold_idx
    return folds


def evaluate_predictions_by_slice(
    df: pl.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    slice_col: str,
    min_count: int = 100,
) -> list[dict[str, Any]]:
    """Compute ROC-AUC and positive rate across sub-populations of `slice_col`."""
    if slice_col not in df.columns:
        raise ValueError(f"Slice column '{slice_col}' not found in DataFrame.")
    if len(y_true) != df.height or len(y_pred) != df.height:
        raise ValueError("y_true and y_pred lengths must match df.height.")

    slice_series = df[slice_col].cast(pl.String).fill_null("MISSING")
    eval_df = pl.DataFrame(
        {
            "slice_val": slice_series,
            "y_true": np.asarray(y_true, dtype=np.int32),
            "y_pred": np.asarray(y_pred, dtype=np.float64),
        }
    )

    unique_vals = eval_df["slice_val"].unique().sort().to_list()
    results: list[dict[str, Any]] = []

    for val in unique_vals:
        sub = eval_df.filter(pl.col("slice_val") == val)
        count = sub.height
        if count < min_count:
            continue

        y_t = sub["y_true"].to_numpy()
        if np.unique(y_t).size < 2:
            continue

        y_p = sub["y_pred"].to_numpy()
        auc = float(roc_auc_score(y_t, y_p))
        pos_rate = float(np.mean(y_t))

        results.append(
            {
                "slice_col": slice_col,
                "slice_value": val,
                "count": int(count),
                "positive_rate": pos_rate,
                "roc_auc": auc,
            }
        )

    results.sort(key=lambda item: item["count"], reverse=True)
    return results


def _is_categorical_dtype(dtype: pl.DataType) -> bool:
    """Check whether a Polars DataType represents string or categorical values."""
    return dtype in (pl.String, pl.Utf8, pl.Categorical, pl.Enum)


def encode_polars_for_lgbm(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame | None = None,
    feature_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, list[str], list[int]]:
    """Convert Polars feature columns into float32 NumPy matrices with deterministic encoding.

    String and Categorical columns are deterministically mapped to integer codes 0..K-1
    learned from sorted unique non-null values in `train_df`, while nulls and unseen
    categories in `test_df` are mapped to -1.0.
    """
    if feature_cols is None:
        feature_cols = list(train_df.columns)

    train_exprs: list[pl.Expr] = []
    test_exprs: list[pl.Expr] = []
    categorical_indices: list[int] = []

    for idx, col in enumerate(feature_cols):
        dtype = train_df.schema[col]
        if _is_categorical_dtype(dtype):
            categorical_indices.append(idx)
            s_train = train_df[col].cast(pl.String)
            unique_cats = s_train.drop_nulls().unique().sort().to_list()
            cat_map = {cat: float(code) for code, cat in enumerate(unique_cats)}

            train_exprs.append(
                pl.col(col)
                .cast(pl.String)
                .replace_strict(cat_map, default=-1.0, return_dtype=pl.Float32)
                .fill_null(-1.0)
                .alias(col)
            )
            if test_df is not None:
                test_exprs.append(
                    pl.col(col)
                    .cast(pl.String)
                    .replace_strict(cat_map, default=-1.0, return_dtype=pl.Float32)
                    .fill_null(-1.0)
                    .alias(col)
                )
        else:
            train_exprs.append(pl.col(col).cast(pl.Float32).alias(col))
            if test_df is not None:
                test_exprs.append(pl.col(col).cast(pl.Float32).alias(col))

    x_train = (
        train_df.select(train_exprs).to_numpy().astype(np.float32, copy=False)
        if feature_cols
        else np.empty((train_df.height, 0), dtype=np.float32)
    )

    x_test: np.ndarray | None = None
    if test_df is not None:
        x_test = (
            test_df.select(test_exprs).to_numpy().astype(np.float32, copy=False)
            if feature_cols
            else np.empty((test_df.height, 0), dtype=np.float32)
        )

    return x_train, x_test, list(feature_cols), categorical_indices


def run_adversarial_validation(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    exclude_cols: list[str] | None = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run adversarial validation between train_df and test_df to detect covariate shift."""
    excluded = {"SK_ID_CURR", "TARGET"}
    if exclude_cols:
        excluded.update(exclude_cols)

    test_cols_set = set(test_df.columns)
    feature_cols = [
        c for c in train_df.columns if c in test_cols_set and c not in excluded
    ]
    if not feature_cols:
        raise ValueError("No common feature columns found for adversarial validation.")

    x_train, x_test, feature_names, cat_indices = encode_polars_for_lgbm(
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
    )
    assert x_test is not None

    x_all = np.vstack([x_train, x_test])
    y_all = np.concatenate(
        [
            np.zeros(x_train.shape[0], dtype=np.int32),
            np.ones(x_test.shape[0], dtype=np.int32),
        ]
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_preds = np.zeros(x_all.shape[0], dtype=np.float64)
    fold_aucs: list[float] = []
    gain_importances = np.zeros(len(feature_names), dtype=np.float64)

    for tr_idx, val_idx in skf.split(x_all, y_all):
        model = lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=31,
            random_state=random_state,
            verbose=-1,
            n_jobs=4,
            importance_type="gain",
        )
        fit_params: dict[str, Any] = {}
        if cat_indices:
            fit_params["categorical_feature"] = cat_indices

        model.fit(x_all[tr_idx], y_all[tr_idx], **fit_params)
        val_preds = model.predict_proba(x_all[val_idx])[:, 1]
        oof_preds[val_idx] = val_preds
        fold_aucs.append(float(roc_auc_score(y_all[val_idx], val_preds)))
        gain_importances += model.booster_.feature_importance(importance_type="gain") / n_splits

    overall_auc = float(roc_auc_score(y_all, oof_preds))
    top_indices = np.argsort(gain_importances)[::-1][:10]
    top_drift_features: list[dict[str, float | str]] = [
        {
            "feature": feature_names[idx],
            "mean_gain": float(gain_importances[idx]),
        }
        for idx in top_indices
    ]

    return {
        "adversarial_roc_auc": overall_auc,
        "fold_aucs": fold_aucs,
        "top_drift_features": top_drift_features,
    }
