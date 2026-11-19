"""Atomic ablation A2: External source divergences, payment & rounding signals, and regional purchasing power."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import polars as pl

from src.experiments.ablation_harness import evaluate_ablation_candidate

A2_FLOAT_FEATURES: list[str] = [
    "EXT_DIFF_2_3",
    "EXT_DIFF_1_2",
    "EXT_DIFF_1_3",
    "EXT_ABS_DIFF_2_3",
    "EXT_MEAN_div_CREDIT_INCOME",
    "EXT_MEAN_div_ANNUITY_INCOME",
    "PAYMENT_RATE",
    "REGIONAL_PURCHASING_POWER",
    "CREDIT_TO_REG_POP",
]

A2_INT_FEATURES: list[str] = [
    "CREDIT_MOD_1000_FLAG",
    "GOODS_MOD_1000_FLAG",
    "ANNUITY_MOD_100_FLAG",
]

A2_FEATURE_NAMES: list[str] = [
    "EXT_DIFF_2_3",
    "EXT_DIFF_1_2",
    "EXT_DIFF_1_3",
    "EXT_ABS_DIFF_2_3",
    "EXT_MEAN_div_CREDIT_INCOME",
    "EXT_MEAN_div_ANNUITY_INCOME",
    "PAYMENT_RATE",
    "CREDIT_MOD_1000_FLAG",
    "GOODS_MOD_1000_FLAG",
    "ANNUITY_MOD_100_FLAG",
    "REGIONAL_PURCHASING_POWER",
    "CREDIT_TO_REG_POP",
]


def _a2_feature_expressions() -> list[pl.Expr]:
    """Return deterministic Polars expressions for A2 candidate features."""
    return [
        (pl.col("EXT_SOURCE_2") - pl.col("EXT_SOURCE_3")).alias("EXT_DIFF_2_3"),
        (pl.col("EXT_SOURCE_1") - pl.col("EXT_SOURCE_2")).alias("EXT_DIFF_1_2"),
        (pl.col("EXT_SOURCE_1") - pl.col("EXT_SOURCE_3")).alias("EXT_DIFF_1_3"),
        (pl.col("EXT_SOURCE_2") - pl.col("EXT_SOURCE_3")).abs().alias("EXT_ABS_DIFF_2_3"),
        (pl.col("EXT_SOURCE_MEAN") / (pl.col("CREDIT_TO_INCOME_RATIO") + 1e-3)).alias(
            "EXT_MEAN_div_CREDIT_INCOME"
        ),
        (pl.col("EXT_SOURCE_MEAN") / (pl.col("ANNUITY_TO_INCOME_RATIO") + 1e-3)).alias(
            "EXT_MEAN_div_ANNUITY_INCOME"
        ),
        (pl.col("AMT_ANNUITY") / pl.col("AMT_CREDIT")).alias("PAYMENT_RATE"),
        ((pl.col("AMT_CREDIT") % 1000.0) == 0.0).cast(pl.Int8).alias("CREDIT_MOD_1000_FLAG"),
        ((pl.col("AMT_GOODS_PRICE") % 1000.0) == 0.0).cast(pl.Int8).alias("GOODS_MOD_1000_FLAG"),
        ((pl.col("AMT_ANNUITY") % 100.0) == 0.0).cast(pl.Int8).alias("ANNUITY_MOD_100_FLAG"),
        (pl.col("AMT_INCOME_TOTAL") * pl.col("REGION_POPULATION_RELATIVE")).alias(
            "REGIONAL_PURCHASING_POWER"
        ),
        (pl.col("AMT_CREDIT") * pl.col("REGION_POPULATION_RELATIVE")).alias("CREDIT_TO_REG_POP"),
    ]


def _apply_a2_to_frame(df: pl.DataFrame) -> pl.DataFrame:
    """Compute A2 features on a single Polars DataFrame and sanitize infinite values."""
    out = df.with_columns(_a2_feature_expressions())
    sanitize_exprs = [
        pl.when(pl.col(col).is_infinite()).then(None).otherwise(pl.col(col)).alias(col)
        for col in A2_FLOAT_FEATURES
    ]
    return out.with_columns(sanitize_exprs)


def compute_a2_features(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """Add A2 external divergence, payment, rounding, and regional features to train and test."""
    train_out = _apply_a2_to_frame(train_df)
    test_out = _apply_a2_to_frame(test_df)
    return train_out, test_out, list(A2_FEATURE_NAMES)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the A2 ablation experiment."""
    parser = argparse.ArgumentParser(
        description="Run atomic ablation A2 (external divergences, payment & regional signals)."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="exp_a2_ext_div_signals",
        help="MLflow run name for the ablation experiment.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Load processed parquet datasets, compute A2 features, and evaluate via ablation harness."""
    args = _parse_args(argv)
    train_path = Path("data/processed/train_fe.parquet")
    test_path = Path("data/processed/test_fe.parquet")

    train_df = pl.read_parquet(train_path)
    test_df = pl.read_parquet(test_path)

    train_out, _test_out, added_cols = compute_a2_features(train_df, test_df)

    return evaluate_ablation_candidate(
        "A2_ext_div_signals",
        train_out,
        added_cols,
        run_name=args.run_name,
        output_json_path="reports/ablations/a2_ext_div_signals.json",
    )


if __name__ == "__main__":
    main()
