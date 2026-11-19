"""Domain Feature Engineering pipeline using Polars, Parquet versioning, and MLflow."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import matplotlib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import polars as pl
import seaborn as sns
from sklearn.metrics import roc_auc_score

from src.utils.mlflow_tracking import (
    ensure_raw_parquet_datasets,
    init_mlflow_run,
    log_dataset_version,
    log_figures_as_artifacts,
    write_and_log_artifact,
)
from src.validation import CVConfig, get_cv_splits

matplotlib.use("Agg")

ANOMALY_DAYS_EMPLOYED = 365243

DAYS_COLS: tuple[str, ...] = (
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "DAYS_REGISTRATION",
    "DAYS_ID_PUBLISH",
    "DAYS_LAST_PHONE_CHANGE",
)

EXT_SOURCE_COLS: tuple[str, ...] = (
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
)

BUREAU_REQ_COLS: tuple[str, ...] = (
    "AMT_REQ_CREDIT_BUREAU_HOUR",
    "AMT_REQ_CREDIT_BUREAU_MON",
    "AMT_REQ_CREDIT_BUREAU_QRT",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
)

CATEGORICAL_COLS: tuple[str, ...] = (
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
    "ORGANIZATION_TYPE",
)

OOF_TE_COLS: tuple[str, ...] = (
    "ORGANIZATION_TYPE",
    "OCCUPATION_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
)

GROUP_AGG_SPECS: tuple[tuple[str, list[str]], ...] = (
    ("INC_TYPE", ["NAME_INCOME_TYPE"]),
    ("EDU_TYPE", ["NAME_EDUCATION_TYPE"]),
    ("OCC_TYPE", ["OCCUPATION_TYPE"]),
    ("GEN_EDU", ["CODE_GENDER", "NAME_EDUCATION_TYPE"]),
)

GROUP_TARGET_METRICS: tuple[str, ...] = (
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "CREDIT_TO_ANNUITY_RATIO",
    "EXT_SOURCE_MEAN",
)


def _apply_row_level_blocks_a_to_d(
    df: pl.DataFrame,
    base_feature_cols: list[str],
) -> pl.DataFrame:
    """Apply row-level deterministic Polars expressions for Blocks A, B, C, and D."""
    # Pre-clean raw missing counts before modifying columns
    out = df.with_columns(
        [
            pl.sum_horizontal(pl.col(c).is_null().cast(pl.Int32) for c in base_feature_cols).alias(
                "ROW_MISSING_COUNT"
            ),
            pl.sum_horizontal(pl.col(c).is_null().cast(pl.Int32) for c in EXT_SOURCE_COLS).alias(
                "EXT_SOURCE_MISSING_COUNT"
            ),
            pl.sum_horizontal(pl.col(c).is_null().cast(pl.Int32) for c in BUREAU_REQ_COLS).alias(
                "BUREAU_REQ_MISSING_COUNT"
            ),
            (pl.col("DAYS_EMPLOYED") == ANOMALY_DAYS_EMPLOYED)
            .fill_null(False)
            .cast(pl.Int8)
            .alias("DAYS_EMPLOYED_ANOM"),
        ]
    )

    # Block A: Replace DAYS_EMPLOYED == 365243 and any value > 0 in DAYS_* with None (null)
    days_clean_exprs: list[pl.Expr] = []
    for col in DAYS_COLS:
        if col not in out.columns:
            continue
        cond = (pl.col(col) > 0) | (
            (pl.col(col) == ANOMALY_DAYS_EMPLOYED) if col == "DAYS_EMPLOYED" else pl.lit(False)
        )
        days_clean_exprs.append(
            pl.when(cond).then(None).otherwise(pl.col(col)).cast(pl.Float64).alias(col)
        )
    out = out.with_columns(days_clean_exprs)

    # Temporal variables in positive years
    out = out.with_columns(
        [
            (-pl.col("DAYS_BIRTH") / 365.25).alias("AGE_YEARS"),
            (-pl.col("DAYS_EMPLOYED") / 365.25).alias("EMPLOYED_YEARS"),
            (-pl.col("DAYS_REGISTRATION") / 365.25).alias("REGISTRATION_YEARS"),
            (-pl.col("DAYS_ID_PUBLISH") / 365.25).alias("ID_PUBLISH_YEARS"),
            (-pl.col("DAYS_LAST_PHONE_CHANGE") / 365.25).alias("PHONE_CHANGE_YEARS"),
        ]
    )

    # Block B: Financial ratios & credit affordability
    fam_clipped = pl.col("CNT_FAM_MEMBERS").cast(pl.Float64).clip(lower_bound=1.0)
    out = out.with_columns(
        [
            (pl.col("AMT_CREDIT") / pl.col("AMT_INCOME_TOTAL")).alias("CREDIT_TO_INCOME_RATIO"),
            (pl.col("AMT_ANNUITY") / pl.col("AMT_INCOME_TOTAL")).alias("ANNUITY_TO_INCOME_RATIO"),
            (pl.col("AMT_CREDIT") / pl.col("AMT_ANNUITY")).alias("CREDIT_TO_ANNUITY_RATIO"),
            (pl.col("AMT_CREDIT") / pl.col("AMT_GOODS_PRICE")).alias("CREDIT_TO_GOODS_RATIO"),
            (pl.col("AMT_GOODS_PRICE") - pl.col("AMT_CREDIT")).alias("GOODS_MINUS_CREDIT"),
            (pl.col("AMT_ANNUITY") / pl.col("AMT_GOODS_PRICE")).alias("ANNUITY_TO_GOODS_RATIO"),
            (pl.col("AMT_INCOME_TOTAL") / fam_clipped).alias("INCOME_PER_FAM_MEMBER"),
            (pl.col("AMT_CREDIT") / fam_clipped).alias("CREDIT_PER_FAM_MEMBER"),
            (pl.col("AMT_INCOME_TOTAL") - pl.col("AMT_ANNUITY")).alias("INCOME_MINUS_ANNUITY"),
            (pl.col("CNT_CHILDREN").cast(pl.Float64) / fam_clipped).alias("CHILDREN_TO_FAM_RATIO"),
            pl.col("AMT_INCOME_TOTAL").cast(pl.Float64).log1p().alias("LOG_AMT_INCOME_TOTAL"),
            pl.col("AMT_CREDIT").cast(pl.Float64).log1p().alias("LOG_AMT_CREDIT"),
            pl.col("AMT_ANNUITY").cast(pl.Float64).log1p().alias("LOG_AMT_ANNUITY"),
        ]
    )

    # Block C: Temporal stability, contact flags, and bureau inquiry ratios
    out = out.with_columns(
        [
            (pl.col("EMPLOYED_YEARS") / pl.col("AGE_YEARS")).alias("EMPLOYED_TO_AGE_RATIO"),
            (pl.col("AGE_YEARS") - pl.col("EMPLOYED_YEARS")).alias("AGE_AT_EMPLOYMENT_START"),
            (pl.col("OWN_CAR_AGE").cast(pl.Float64) / pl.col("AGE_YEARS")).alias("CAR_TO_AGE_RATIO"),
            (pl.col("OWN_CAR_AGE").cast(pl.Float64) / (pl.col("EMPLOYED_YEARS") + 0.01)).alias(
                "CAR_TO_EMPLOYED_RATIO"
            ),
            (pl.col("ID_PUBLISH_YEARS") / pl.col("AGE_YEARS")).alias("ID_PUBLISH_TO_AGE_RATIO"),
            (pl.col("REGISTRATION_YEARS") / pl.col("AGE_YEARS")).alias("REGISTRATION_TO_AGE_RATIO"),
            (pl.col("PHONE_CHANGE_YEARS") / pl.col("AGE_YEARS")).alias("PHONE_CHANGE_TO_AGE_RATIO"),
            (
                pl.col("FLAG_MOBIL").cast(pl.Int32)
                + pl.col("FLAG_EMP_PHONE").cast(pl.Int32)
                + pl.col("FLAG_WORK_PHONE").cast(pl.Int32)
            ).alias("CONTACT_FLAGS_SUM"),
            pl.sum_horizontal(pl.col(c).cast(pl.Float64).fill_null(0.0) for c in BUREAU_REQ_COLS).alias(
                "BUREAU_REQ_TOTAL"
            ),
            (
                (
                    pl.col("AMT_REQ_CREDIT_BUREAU_HOUR").cast(pl.Float64).fill_null(0.0)
                    + pl.col("AMT_REQ_CREDIT_BUREAU_MON").cast(pl.Float64).fill_null(0.0)
                )
                / (pl.col("AMT_REQ_CREDIT_BUREAU_YEAR").cast(pl.Float64).fill_null(0.0) + 1.0)
            ).alias("BUREAU_REQ_SHORT_TO_YEAR_RATIO"),
        ]
    )

    # Block D: Horizontal statistics & non-linear interactions of EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3
    out = out.with_columns(
        [
            pl.mean_horizontal("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3").alias("EXT_SOURCE_MEAN"),
            pl.min_horizontal("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3").alias("EXT_SOURCE_MIN"),
            pl.max_horizontal("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3").alias("EXT_SOURCE_MAX"),
        ]
    )

    # Horizontal sample standard deviation across available EXT_SOURCE values per row
    ext_valid_n = pl.sum_horizontal(pl.col(c).is_not_null().cast(pl.Int32) for c in EXT_SOURCE_COLS)
    ext_sq_diff_sum = pl.sum_horizontal(
        ((pl.col(c) - pl.col("EXT_SOURCE_MEAN")).pow(2)).fill_null(0.0) for c in EXT_SOURCE_COLS
    )
    ext_std_expr = (
        pl.when(ext_valid_n > 1)
        .then((ext_sq_diff_sum / (ext_valid_n.cast(pl.Float64) - 1.0)).sqrt())
        .otherwise(None)
        .alias("EXT_SOURCE_STD")
    )

    out = out.with_columns(
        [
            (pl.col("EXT_SOURCE_MAX") - pl.col("EXT_SOURCE_MIN")).alias("EXT_SOURCE_RANGE"),
            ext_std_expr,
            (
                2.0 * pl.col("EXT_SOURCE_1").fill_null(pl.col("EXT_SOURCE_MEAN"))
                + 3.0 * pl.col("EXT_SOURCE_2").fill_null(pl.col("EXT_SOURCE_MEAN"))
                + 3.0 * pl.col("EXT_SOURCE_3").fill_null(pl.col("EXT_SOURCE_MEAN"))
            ).alias("EXT_SOURCE_WEIGHTED"),
            (pl.col("EXT_SOURCE_1") * pl.col("EXT_SOURCE_2")).alias("EXT_SOURCE_1_x_2"),
            (pl.col("EXT_SOURCE_2") * pl.col("EXT_SOURCE_3")).alias("EXT_SOURCE_2_x_3"),
            (pl.col("EXT_SOURCE_1") * pl.col("EXT_SOURCE_3")).alias("EXT_SOURCE_1_x_3"),
            (pl.col("EXT_SOURCE_1") * pl.col("EXT_SOURCE_2") * pl.col("EXT_SOURCE_3")).alias(
                "EXT_SOURCE_1_x_2_x_3"
            ),
            (pl.col("EXT_SOURCE_MEAN") / (pl.col("CREDIT_TO_ANNUITY_RATIO") + 1.0)).alias(
                "EXT_MEAN_div_CREDIT_ANNUITY"
            ),
            (pl.col("EXT_SOURCE_MEAN") * pl.col("AGE_YEARS")).alias("EXT_MEAN_x_AGE"),
            (pl.col("EXT_SOURCE_MEAN") / pl.col("REGION_RATING_CLIENT").cast(pl.Float64)).alias(
                "EXT_MEAN_div_REGION_RATING"
            ),
        ]
    )

    return out


def _apply_group_aggregations_fit_on_train(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """Compute contextual group aggregations fitted exclusively on train_df and join to train/test."""
    created_cols: list[str] = []

    for prefix, group_cols in GROUP_AGG_SPECS:
        agg_exprs: list[pl.Expr] = []
        for metric in GROUP_TARGET_METRICS:
            mean_col = f"GRP_{prefix}_{metric}_MEAN"
            std_col = f"GRP_{prefix}_{metric}_STD"
            agg_exprs.extend(
                [
                    pl.col(metric).mean().cast(pl.Float64).alias(mean_col),
                    pl.col(metric).std().cast(pl.Float64).alias(std_col),
                ]
            )
            created_cols.extend([mean_col, std_col])

        grp_stats = train_df.group_by(group_cols).agg(agg_exprs)
        train_df = train_df.join(grp_stats, on=group_cols, how="left")
        test_df = test_df.join(grp_stats, on=group_cols, how="left")

        ratio_diff_exprs: list[pl.Expr] = []
        for metric in GROUP_TARGET_METRICS:
            mean_col = f"GRP_{prefix}_{metric}_MEAN"
            ratio_col = f"{metric}_TO_GRP_{prefix}_MEAN_RATIO"
            diff_col = f"{metric}_MINUS_GRP_{prefix}_MEAN"
            ratio_diff_exprs.extend(
                [
                    (pl.col(metric) / pl.col(mean_col)).cast(pl.Float64).alias(ratio_col),
                    (pl.col(metric) - pl.col(mean_col)).cast(pl.Float64).alias(diff_col),
                ]
            )
            created_cols.extend([ratio_col, diff_col])

        train_df = train_df.with_columns(ratio_diff_exprs)
        test_df = test_df.with_columns(ratio_diff_exprs)

    return train_df, test_df, created_cols


def _apply_frequency_encoding_fit_on_train(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """Compute frequency encoding on train_df for the 8 categorical columns and map to train/test."""
    created_cols: list[str] = []
    n_train = float(train_df.height)

    for col in CATEGORICAL_COLS:
        if col not in train_df.columns:
            continue
        freq_col = f"{col}_FREQ"
        freq_table = (
            train_df.group_by(col)
            .agg((pl.len().cast(pl.Float64) / n_train).alias(freq_col))
        )
        train_df = train_df.join(freq_table, on=col, how="left").with_columns(
            pl.col(freq_col).fill_null(0.0).cast(pl.Float64)
        )
        test_df = test_df.join(freq_table, on=col, how="left").with_columns(
            pl.col(freq_col).fill_null(0.0).cast(pl.Float64)
        )
        created_cols.append(freq_col)

    return train_df, test_df, created_cols


def _apply_oof_target_encoding(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
    smoothing_m: float = 20.0,
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """Compute smoothed Out-Of-Fold Target Encoding (m-estimate) using get_cv_splits from src.validation."""
    cv_cfg = CVConfig(strategy="stratified_kfold", n_splits=n_splits, random_state=random_state)
    splits = get_cv_splits(train_df, target_col="TARGET", config=cv_cfg)
    global_prior = float(train_df["TARGET"].mean())

    created_cols: list[str] = []
    train_te_series: list[pl.Series] = []
    test_join_tables: list[tuple[str, str, pl.DataFrame]] = []

    for col in OOF_TE_COLS:
        if col not in train_df.columns:
            continue
        te_col = f"{col}_OOF_TE"
        oof_values = np.full(train_df.height, global_prior, dtype=np.float64)

        col_series = train_df[col].cast(pl.String).fill_null("__MISSING__")
        target_series = train_df["TARGET"].cast(pl.Float64)
        base_cat_df = pl.DataFrame({"_cat": col_series, "TARGET": target_series})

        for tr_idx, val_idx in splits:
            tr_fold_df = base_cat_df[tr_idx]
            val_fold_df = base_cat_df[val_idx].select("_cat")

            fold_prior = float(tr_fold_df["TARGET"].mean())
            fold_stats = (
                tr_fold_df.group_by("_cat")
                .agg(
                    [
                        pl.len().cast(pl.Float64).alias("_n"),
                        pl.col("TARGET").sum().cast(pl.Float64).alias("_sum_y"),
                    ]
                )
                .with_columns(
                    ((pl.col("_sum_y") + smoothing_m * fold_prior) / (pl.col("_n") + smoothing_m)).alias(
                        "_te"
                    )
                )
                .select(["_cat", "_te"])
            )

            mapped_val = (
                val_fold_df.join(fold_stats, on="_cat", how="left")
                .with_columns(pl.col("_te").fill_null(fold_prior))["_te"]
                .to_numpy()
            )
            oof_values[val_idx] = mapped_val

        train_te_series.append(pl.Series(name=te_col, values=oof_values, dtype=pl.Float64))

        # Full train smoothed target encoding map for test_df
        full_stats = (
            base_cat_df.group_by("_cat")
            .agg(
                [
                    pl.len().cast(pl.Float64).alias("_n"),
                    pl.col("TARGET").sum().cast(pl.Float64).alias("_sum_y"),
                ]
            )
            .with_columns(
                ((pl.col("_sum_y") + smoothing_m * global_prior) / (pl.col("_n") + smoothing_m)).alias(
                    te_col
                )
            )
            .select(["_cat", te_col])
        )
        test_join_tables.append((col, te_col, full_stats))
        created_cols.append(te_col)

    train_df = train_df.with_columns(train_te_series)

    for col, te_col, full_stats in test_join_tables:
        test_df = (
            test_df.with_columns(pl.col(col).cast(pl.String).fill_null("__MISSING__").alias("_cat"))
            .join(full_stats, on="_cat", how="left")
            .with_columns(pl.col(te_col).fill_null(global_prior).cast(pl.Float64))
            .drop("_cat")
        )

    return train_df, test_df, created_cols


def _sanitize_infinities_and_align(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Replace infinite values in floating columns with null and align schemas strictly."""
    float_dtypes = (pl.Float32, pl.Float64)

    train_float_exprs = [
        pl.when(pl.col(c).is_infinite()).then(None).otherwise(pl.col(c)).alias(c)
        for c, dtype in train_df.schema.items()
        if dtype in float_dtypes
    ]
    if train_float_exprs:
        train_df = train_df.with_columns(train_float_exprs)

    test_float_exprs = [
        pl.when(pl.col(c).is_infinite()).then(None).otherwise(pl.col(c)).alias(c)
        for c, dtype in test_df.schema.items()
        if dtype in float_dtypes
    ]
    if test_float_exprs:
        test_df = test_df.with_columns(test_float_exprs)

    # Order columns identically: SK_ID_CURR, TARGET (only in train), followed by all feature columns
    feature_cols = [c for c in train_df.columns if c != "TARGET"]
    train_ordered_cols = (
        ["SK_ID_CURR", "TARGET"] + [c for c in feature_cols if c != "SK_ID_CURR"]
        if "TARGET" in train_df.columns
        else feature_cols
    )
    test_ordered_cols = ["SK_ID_CURR"] + [c for c in feature_cols if c != "SK_ID_CURR"]

    train_df = train_df.select(train_ordered_cols)

    # Ensure exact dtype alignment between train_df and test_df for all shared columns
    cast_exprs = [
        pl.col(c).cast(train_df.schema[c]).alias(c) for c in test_ordered_cols
    ]
    test_df = test_df.select(cast_exprs)

    return train_df, test_df


def build_features(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Build leakage-free domain features in Polars across Blocks A, B, C, D, and E."""
    base_feature_cols = [c for c in train_df.columns if c not in ("SK_ID_CURR", "TARGET")]

    train_anom_count = int((train_df["DAYS_EMPLOYED"] == ANOMALY_DAYS_EMPLOYED).sum())
    test_anom_count = int((test_df["DAYS_EMPLOYED"] == ANOMALY_DAYS_EMPLOYED).sum())

    # Apply row-level deterministic transformations (Blocks A, B, C, D)
    train_fe = _apply_row_level_blocks_a_to_d(train_df, base_feature_cols=base_feature_cols)
    test_fe = _apply_row_level_blocks_a_to_d(test_df, base_feature_cols=base_feature_cols)

    # Apply Block E (fit exclusively on train_fe)
    train_fe, test_fe, group_agg_cols = _apply_group_aggregations_fit_on_train(train_fe, test_fe)
    train_fe, test_fe, freq_cols = _apply_frequency_encoding_fit_on_train(train_fe, test_fe)
    train_fe, test_fe, oof_te_cols = _apply_oof_target_encoding(
        train_fe,
        test_fe,
        n_splits=n_splits,
        random_state=random_state,
        smoothing_m=20.0,
    )

    # Sanitize infinities and verify schema alignment
    train_fe, test_fe = _sanitize_infinities_and_align(train_fe, test_fe)

    block_catalog: dict[str, list[str]] = {
        "block_a_anomalies_and_temporal": [
            "DAYS_EMPLOYED_ANOM",
            "AGE_YEARS",
            "EMPLOYED_YEARS",
            "REGISTRATION_YEARS",
            "ID_PUBLISH_YEARS",
            "PHONE_CHANGE_YEARS",
            "ROW_MISSING_COUNT",
            "EXT_SOURCE_MISSING_COUNT",
            "BUREAU_REQ_MISSING_COUNT",
        ],
        "block_b_financial_ratios": [
            "CREDIT_TO_INCOME_RATIO",
            "ANNUITY_TO_INCOME_RATIO",
            "CREDIT_TO_ANNUITY_RATIO",
            "CREDIT_TO_GOODS_RATIO",
            "GOODS_MINUS_CREDIT",
            "ANNUITY_TO_GOODS_RATIO",
            "INCOME_PER_FAM_MEMBER",
            "CREDIT_PER_FAM_MEMBER",
            "INCOME_MINUS_ANNUITY",
            "CHILDREN_TO_FAM_RATIO",
            "LOG_AMT_INCOME_TOTAL",
            "LOG_AMT_CREDIT",
            "LOG_AMT_ANNUITY",
        ],
        "block_c_stability_and_contact": [
            "EMPLOYED_TO_AGE_RATIO",
            "AGE_AT_EMPLOYMENT_START",
            "CAR_TO_AGE_RATIO",
            "CAR_TO_EMPLOYED_RATIO",
            "ID_PUBLISH_TO_AGE_RATIO",
            "REGISTRATION_TO_AGE_RATIO",
            "PHONE_CHANGE_TO_AGE_RATIO",
            "CONTACT_FLAGS_SUM",
            "BUREAU_REQ_TOTAL",
            "BUREAU_REQ_SHORT_TO_YEAR_RATIO",
        ],
        "block_d_ext_source_interactions": [
            "EXT_SOURCE_MEAN",
            "EXT_SOURCE_MIN",
            "EXT_SOURCE_MAX",
            "EXT_SOURCE_RANGE",
            "EXT_SOURCE_STD",
            "EXT_SOURCE_WEIGHTED",
            "EXT_SOURCE_1_x_2",
            "EXT_SOURCE_2_x_3",
            "EXT_SOURCE_1_x_3",
            "EXT_SOURCE_1_x_2_x_3",
            "EXT_MEAN_div_CREDIT_ANNUITY",
            "EXT_MEAN_x_AGE",
            "EXT_MEAN_div_REGION_RATING",
        ],
        "block_e_contextual_groups_and_oof_te": group_agg_cols + freq_cols + oof_te_cols,
    }

    engineered_cols = [
        col for cols in block_catalog.values() for col in cols
    ]

    metadata: dict[str, Any] = {
        "raw_train_shape": train_df.shape,
        "raw_test_shape": test_df.shape,
        "processed_train_shape": train_fe.shape,
        "processed_test_shape": test_fe.shape,
        "total_features_excluding_id_target": len([c for c in test_fe.columns if c != "SK_ID_CURR"]),
        "engineered_features_count": len(engineered_cols),
        "engineered_features": engineered_cols,
        "block_catalog": block_catalog,
        "train_days_employed_anom_count": train_anom_count,
        "test_days_employed_anom_count": test_anom_count,
        "n_splits_oof_te": n_splits,
        "smoothing_m_oof_te": 20.0,
    }

    return train_fe, test_fe, metadata


def compute_all_features_univariate_auc(
    train_fe: pl.DataFrame,
    engineered_cols: set[str],
    target_col: str = "TARGET",
) -> pl.DataFrame:
    """Compute univariate ROC-AUC and Pearson correlation for all numeric features on train_fe."""
    excluded = {"SK_ID_CURR", target_col}
    numeric_cols = [
        c for c, dtype in train_fe.schema.items() if c not in excluded and dtype.is_numeric()
    ]

    rows: list[dict[str, Any]] = []
    n_total = train_fe.height

    for col in numeric_cols:
        sub = train_fe.select([col, target_col]).drop_nulls()
        n_valid = sub.height
        if n_valid < 10:
            continue

        x = sub[col].to_numpy().astype(np.float64)
        y = sub[target_col].to_numpy().astype(np.int32)

        if np.unique(x).size < 2 or np.unique(y).size < 2:
            raw_auc = 0.5
            corr = 0.0
        else:
            raw_auc = float(roc_auc_score(y, x))
            corr_val = sub.select(pl.corr(col, target_col)).item()
            corr = float(corr_val) if corr_val is not None and not np.isnan(corr_val) else 0.0

        effective_auc = max(raw_auc, 1.0 - raw_auc)
        rows.append(
            {
                "feature": col,
                "is_engineered": col in engineered_cols,
                "valid_count": n_valid,
                "missing_pct": ((n_total - n_valid) / n_total) * 100.0,
                "roc_auc_raw": raw_auc,
                "roc_auc_effective": effective_auc,
                "gini_abs": 2.0 * effective_auc - 1.0,
                "pearson_corr": corr,
                "abs_pearson_corr": abs(corr),
            }
        )

    return pl.DataFrame(rows).sort("roc_auc_effective", descending=True)


def build_fe_diagnostic_figures(
    train_fe: pl.DataFrame,
    univariate_df: pl.DataFrame,
) -> dict[str, plt.Figure]:
    """Generate 2 diagnostic figures for MLflow without writing to workspace root."""
    sns.set_theme(style="whitegrid")
    figures: dict[str, plt.Figure] = {}

    # Figure 1: 01_fe_top25_univariate_auc.png
    fig1, ax1 = plt.subplots(figsize=(11, 8))
    top25 = univariate_df.head(25).sort("roc_auc_effective", descending=False)
    colors = [
        "#1f77b4" if is_eng else "#7f7f7f"
        for is_eng in top25["is_engineered"].to_list()
    ]
    bars = ax1.barh(
        top25["feature"].to_list(),
        top25["roc_auc_effective"].to_numpy(),
        color=colors,
        edgecolor="black",
    )
    ax1.axvline(0.5, color="red", linestyle="--", linewidth=1)
    max_auc = float(top25["roc_auc_effective"].max())  # type: ignore[arg-type]
    ax1.set_xlim(0.50, max_auc * 1.04)
    ax1.set_xlabel("Effective Univariate ROC-AUC (max(AUC, 1 - AUC))")
    ax1.set_title(
        "Top 25 Features by Univariate ROC-AUC (Blue = Engineered, Gray = Raw)",
        fontsize=12,
        fontweight="bold",
    )
    for bar, val in zip(bars, top25["roc_auc_effective"].to_list(), strict=False):
        ax1.text(
            val + 0.002,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}",
            va="center",
            fontsize=8.5,
        )
    fig1.tight_layout()
    figures["01_fe_top25_univariate_auc.png"] = fig1

    # Figure 2: 02_fe_ext_source_interactions.png
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4.8))
    interaction_cols = [
        "EXT_SOURCE_WEIGHTED",
        "EXT_SOURCE_MEAN",
        "EXT_MEAN_div_CREDIT_ANNUITY",
    ]
    for idx, col in enumerate(interaction_cols):
        s0 = train_fe.filter(pl.col("TARGET") == 0)[col].drop_nulls().to_numpy()
        s1 = train_fe.filter(pl.col("TARGET") == 1)[col].drop_nulls().to_numpy()
        axes2[idx].hist(s0, bins=40, density=True, alpha=0.55, label="TARGET=0", color="#2b5c8f")
        axes2[idx].hist(s1, bins=40, density=True, alpha=0.55, label="TARGET=1", color="#d95f02")
        axes2[idx].set_title(f"{col} by TARGET", fontsize=11, fontweight="bold")
        axes2[idx].set_xlabel(col)
        axes2[idx].set_ylabel("Density")
        axes2[idx].legend()
    fig2.tight_layout()
    figures["02_fe_ext_source_interactions.png"] = fig2

    return figures


def render_fe_summary_markdown(
    input_train_meta: dict[str, str | int],
    input_test_meta: dict[str, str | int],
    proc_train_meta: dict[str, str | int],
    proc_test_meta: dict[str, str | int],
    fe_meta: dict[str, Any],
    univariate_df: pl.DataFrame,
) -> str:
    """Render comprehensive Markdown documentation for reports/fe_summary.md."""
    block_catalog: dict[str, list[str]] = fe_meta["block_catalog"]

    lines: list[str] = [
        "# Feature Engineering Summary — Home Credit Default Risk (`fe_domain_v1`)",
        "",
        "## 1. Dataset Versioning & SHA-256 Hashes",
        "",
        "| Dataset | Path | Shape (Rows x Cols) | SHA-256 Hash |",
        "| :--- | :--- | :--- | :--- |",
        f"| Input Raw Train | `{input_train_meta['input_raw_train_path']}` | `{input_train_meta['input_raw_train_shape']}` | `{input_train_meta['input_raw_train_sha256']}` |",
        f"| Input Raw Test | `{input_test_meta['input_raw_test_path']}` | `{input_test_meta['input_raw_test_shape']}` | `{input_test_meta['input_raw_test_sha256']}` |",
        f"| Processed Train FE | `{proc_train_meta['processed_train_path']}` | `{proc_train_meta['processed_train_shape']}` | `{proc_train_meta['processed_train_sha256']}` |",
        f"| Processed Test FE | `{proc_test_meta['processed_test_path']}` | `{proc_test_meta['processed_test_shape']}` | `{proc_test_meta['processed_test_sha256']}` |",
        "",
        "### Feature Space Expansion",
        f"- **Raw Train Shape**: `{fe_meta['raw_train_shape'][0]:,} x {fe_meta['raw_train_shape'][1]}`",
        f"- **Raw Test Shape**: `{fe_meta['raw_test_shape'][0]:,} x {fe_meta['raw_test_shape'][1]}`",
        f"- **Processed Train Shape (`train_fe.parquet`)**: `{fe_meta['processed_train_shape'][0]:,} x {fe_meta['processed_train_shape'][1]}`",
        f"- **Processed Test Shape (`test_fe.parquet`)**: `{fe_meta['processed_test_shape'][0]:,} x {fe_meta['processed_test_shape'][1]}`",
        f"- **New Engineered Features Created**: `{fe_meta['engineered_features_count']}`",
        f"- **Total Predictor Columns (excluding `SK_ID_CURR` & `TARGET`)**: `{fe_meta['total_features_excluding_id_target']}`",
        "",
        "---",
        "",
        "## 2. Feature Catalog by Domain Block",
        "",
        "### Block A — Anomaly Cleaning & Temporal Conversions (`9` features)",
        f"- **Sentinel Treatment**: `DAYS_EMPLOYED == 365243` flagged in `DAYS_EMPLOYED_ANOM` (`{fe_meta['train_days_employed_anom_count']:,}` rows in Train, `{fe_meta['test_days_employed_anom_count']:,}` rows in Test) and replaced with `null` along with any `DAYS_* > 0`.",
        f"- **Features**: {', '.join(f'`{c}`' for c in block_catalog['block_a_anomalies_and_temporal'])}",
        "",
        "### Block B — Financial Ratios & Credit Affordability (`13` features)",
        "- **Domain Logic**: Debt-to-income (`CREDIT_TO_INCOME_RATIO`), debt-service-to-income (`ANNUITY_TO_INCOME_RATIO`), implied loan term (`CREDIT_TO_ANNUITY_RATIO`), over-financing vs goods value (`CREDIT_TO_GOODS_RATIO`, `GOODS_MINUS_CREDIT`), family per-capita ratios, and `log1p` transforms of skewed monetary amounts (`AMT_INCOME_TOTAL` max `13.5M`).",
        f"- **Features**: {', '.join(f'`{c}`' for c in block_catalog['block_b_financial_ratios'])}",
        "",
        "### Block C — Temporal Stability, Contact & Bureau Inquiry Ratios (`10` features)",
        "- **Domain Logic**: Career tenure fraction of age (`EMPLOYED_TO_AGE_RATIO`), estimated age at employment start, vehicle age relative to applicant age/tenure, document & registration recency ratios, contact reachability sum, and short-term vs annual credit bureau inquiry intensity.",
        f"- **Features**: {', '.join(f'`{c}`' for c in block_catalog['block_c_stability_and_contact'])}",
        "",
        "### Block D — `EXT_SOURCE` Horizontal Statistics & Non-Linear Interactions (`13` features)",
        "- **Domain Logic**: Horizontal row aggregations (`MEAN`, `MIN`, `MAX`, `RANGE`, sample `STD`), domain-weighted combination (`2*EXT_1 + 3*EXT_2 + 3*EXT_3` with row-mean imputation), pairwise/triple products, and interactions with credit duration (`CREDIT_TO_ANNUITY_RATIO`), age (`AGE_YEARS`), and regional rating (`REGION_RATING_CLIENT`).",
        f"- **Features**: {', '.join(f'`{c}`' for c in block_catalog['block_d_ext_source_interactions'])}",
        "",
        f"### Block E — Contextual Group Aggregations, Frequency Encoding & OOF Target Encoding (`{len(block_catalog['block_e_contextual_groups_and_oof_te'])}` features)",
        "- **Group Aggregations**: Mean and standard deviation of `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `CREDIT_TO_ANNUITY_RATIO`, and `EXT_SOURCE_MEAN` across `['NAME_INCOME_TYPE']`, `['NAME_EDUCATION_TYPE']`, `['OCCUPATION_TYPE']`, and `['CODE_GENDER', 'NAME_EDUCATION_TYPE']`, plus applicant-to-group ratios and differences.",
        "- **Frequency Encoding**: Relative frequency learned on `train_df` for all 8 categorical variables (`*_FREQ`).",
        f"- **Out-Of-Fold Target Encoding**: Stratified {fe_meta['n_splits_oof_te']}-Fold m-estimate smoothed target encoding (`m = {fe_meta['smoothing_m_oof_te']}`) for `ORGANIZATION_TYPE`, `OCCUPATION_TYPE`, `NAME_INCOME_TYPE`, and `NAME_EDUCATION_TYPE`.",
        "",
        "---",
        "",
        "## 3. Top 25 Features by Univariate ROC-AUC on `train_fe.parquet`",
        "",
        "| Rank | Feature | Engineered? | Valid N | Missing % | Raw ROC-AUC | Effective ROC-AUC | Abs Gini | Pearson Corr |",
        "| ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for idx, r in enumerate(univariate_df.head(25).iter_rows(named=True), start=1):
        eng_badge = "Yes" if r["is_engineered"] else "No (Raw)"
        lines.append(
            f"| {idx} | `{r['feature']}` | {eng_badge} | {r['valid_count']:,} | {r['missing_pct']:.2f}% | "
            f"{r['roc_auc_raw']:.4f} | **{r['roc_auc_effective']:.4f}** | {r['gini_abs']:.4f} | {r['pearson_corr']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Anti-Leakage & Data Integrity Guarantees",
            "",
            "1. **Strict Train-Only Fitting for Group & Frequency Statistics**: All group means/standard deviations (`GRP_*`) and categorical frequency tables (`*_FREQ`) are computed exclusively on `train_df` and left-joined onto `train_df` and `test_df`. Unseen categories in `test_df` fall back cleanly to `0.0` (for frequencies) or `null`/global prior without inspecting test distributions.",
            "2. **Out-Of-Fold (OOF) Target Encoding with m-Estimate Smoothing**: Target encoding (`*_OOF_TE`) on `train_df` uses deterministic 5-fold `StratifiedKFold` (`get_cv_splits` from `src.validation`, `random_state=42`). Each validation fold receives target encoding statistics computed strictly from its corresponding 4 training folds with smoothing parameter `m = 20.0`, eliminating in-fold target leakage.",
            "3. **Sentinel & Infinity Sanitization**: `DAYS_EMPLOYED == 365243` and any positive values in `DAYS_*` are converted to `null` prior to ratio construction. All floating-point columns (`Float32`, `Float64`) are scanned for `±inf` via `.is_infinite()` and replaced with `null`.",
            f"4. **Exact Schema & Column Alignment**: `train_fe.parquet` (`{fe_meta['processed_train_shape'][0]:,} x {fe_meta['processed_train_shape'][1]}`) and `test_fe.parquet` (`{fe_meta['processed_test_shape'][0]:,} x {fe_meta['processed_test_shape'][1]}`) share the exact same feature order and Polars data types, differing solely by the presence of `TARGET` in `train_fe.parquet`.",
            "",
        ]
    )

    return "\n".join(lines)


def run_fe_pipeline(
    run_name: str = "fe_domain_v1",
    raw_dir: str | Path = "data/raw",
    processed_dir: str | Path = "data/processed",
    input_dir: str | Path = "input",
    report_path: str | Path = "reports/fe_summary.md",
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Execute the full Polars feature engineering pipeline and log artifacts to MLflow."""
    with init_mlflow_run(
        run_name=run_name,
        tracking_uri=tracking_uri,
        tags={"phase": "phase_3_fe", "stack": "polars_parquet"},
    ):
        parquet_paths = ensure_raw_parquet_datasets(input_dir=input_dir, raw_dir=raw_dir)
        train_raw_path = parquet_paths["train"]
        test_raw_path = parquet_paths["test"]

        train_raw = pl.read_parquet(train_raw_path)
        test_raw = pl.read_parquet(test_raw_path)

        input_train_meta = log_dataset_version(train_raw, train_raw_path, "input_raw_train")
        input_test_meta = log_dataset_version(test_raw, test_raw_path, "input_raw_test")

        train_fe, test_fe, fe_meta = build_features(train_raw, test_raw)

        proc_dir_path = Path(processed_dir)
        proc_dir_path.mkdir(parents=True, exist_ok=True)
        train_fe_path = proc_dir_path / "train_fe.parquet"
        test_fe_path = proc_dir_path / "test_fe.parquet"

        train_fe.write_parquet(train_fe_path)
        test_fe.write_parquet(test_fe_path)

        proc_train_meta = log_dataset_version(train_fe, train_fe_path, "processed_train")
        proc_test_meta = log_dataset_version(test_fe, test_fe_path, "processed_test")

        mlflow.log_metrics(
            {
                "raw_feature_count": float(test_raw.width - 1),
                "processed_feature_count": float(fe_meta["total_features_excluding_id_target"]),
                "engineered_feature_count": float(fe_meta["engineered_features_count"]),
                "train_days_employed_anom_count": float(fe_meta["train_days_employed_anom_count"]),
                "test_days_employed_anom_count": float(fe_meta["test_days_employed_anom_count"]),
            }
        )

        univariate_df = compute_all_features_univariate_auc(
            train_fe,
            engineered_cols=set(fe_meta["engineered_features"]),
        )
        for r in univariate_df.head(10).iter_rows(named=True):
            feat_key = str(r["feature"]).lower()
            mlflow.log_metric(f"fe_univariate_auc_{feat_key}", float(r["roc_auc_effective"]))

        figures = build_fe_diagnostic_figures(train_fe, univariate_df)
        logged_plots = log_figures_as_artifacts(figures, artifact_subdir="plots")

        markdown_content = render_fe_summary_markdown(
            input_train_meta=input_train_meta,
            input_test_meta=input_test_meta,
            proc_train_meta=proc_train_meta,
            proc_test_meta=proc_test_meta,
            fe_meta=fe_meta,
            univariate_df=univariate_df,
        )
        written_report = write_and_log_artifact(
            content=markdown_content,
            output_path=report_path,
            artifact_subdir="reports",
        )

        return {
            "input_train_meta": input_train_meta,
            "input_test_meta": input_test_meta,
            "processed_train_meta": proc_train_meta,
            "processed_test_meta": proc_test_meta,
            "fe_meta": fe_meta,
            "top10_univariate": univariate_df.head(10).to_dicts(),
            "logged_plots": logged_plots,
            "report_path": str(written_report),
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for src.features."""
    parser = argparse.ArgumentParser(
        description="Run Polars domain feature engineering and log Parquet versions to MLflow."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="fe_domain_v1",
        help="MLflow run name (default: fe_domain_v1).",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data/raw",
        help="Directory containing raw Parquet datasets (default: data/raw).",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default="data/processed",
        help="Directory to write processed train_fe.parquet and test_fe.parquet (default: data/processed).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for Domain Feature Engineering."""
    args = parse_args(argv)
    run_fe_pipeline(
        run_name=args.run_name,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
    )


if __name__ == "__main__":
    main()
