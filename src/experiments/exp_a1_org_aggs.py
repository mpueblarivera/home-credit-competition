"""Atomic Ablation A1: Organization & Contract-Income group aggregations and pair frequencies."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from src.experiments.ablation_harness import evaluate_ablation_candidate

A1_TARGET_METRICS: tuple[str, ...] = (
    "EXT_SOURCE_MEAN",
    "EXT_SOURCE_2",
    "CREDIT_TO_ANNUITY_RATIO",
    "AMT_INCOME_TOTAL",
)

A1_GROUP_SPECS: tuple[tuple[str, list[str]], ...] = (
    ("ORG", ["ORGANIZATION_TYPE"]),
    ("CONT_INC", ["NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE"]),
)

A1_PAIR_FREQ_SPECS: tuple[tuple[str, list[str]], ...] = (
    ("FREQ_CONT_INC", ["NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE"]),
    ("FREQ_GEN_EDU", ["CODE_GENDER", "NAME_EDUCATION_TYPE"]),
)

_ZSCORE_EPS: float = 1e-6


def compute_a1_features(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """Fit A1 group aggregations and pair frequencies on train_df and transform train/test."""
    train_out = train_df
    test_out = test_df
    added_cols: list[str] = []

    for grp_name, grp_cols in A1_GROUP_SPECS:
        agg_exprs: list[pl.Expr] = []
        tmp_cols: list[str] = []
        for metric in A1_TARGET_METRICS:
            mean_col = f"__tmp_{grp_name}_{metric}_mean"
            std_col = f"__tmp_{grp_name}_{metric}_std"
            agg_exprs.extend(
                [
                    pl.col(metric).cast(pl.Float64).mean().alias(mean_col),
                    pl.col(metric).cast(pl.Float64).std().alias(std_col),
                ]
            )
            tmp_cols.extend([mean_col, std_col])

        grp_stats = train_df.group_by(grp_cols).agg(agg_exprs)
        train_out = train_out.join(grp_stats, on=grp_cols, how="left")
        test_out = test_out.join(grp_stats, on=grp_cols, how="left")

        feature_exprs: list[pl.Expr] = []
        for metric in A1_TARGET_METRICS:
            mean_col = f"__tmp_{grp_name}_{metric}_mean"
            std_col = f"__tmp_{grp_name}_{metric}_std"
            diff_col = f"{metric}_DIFF_{grp_name}"
            zscore_col = f"{metric}_ZSCORE_{grp_name}"

            diff_expr = (pl.col(metric).cast(pl.Float64) - pl.col(mean_col)).alias(diff_col)
            zscore_expr = (
                (pl.col(metric).cast(pl.Float64) - pl.col(mean_col))
                / (pl.col(std_col) + _ZSCORE_EPS)
            ).alias(zscore_col)

            feature_exprs.extend([diff_expr, zscore_expr])
            added_cols.extend([diff_col, zscore_col])

        train_out = train_out.with_columns(feature_exprs).drop(tmp_cols)
        test_out = test_out.with_columns(feature_exprs).drop(tmp_cols)

    n_train = float(train_df.height)
    for freq_col, grp_cols in A1_PAIR_FREQ_SPECS:
        freq_expr = (
            (pl.len().cast(pl.Float64) / n_train).alias(freq_col)
            if n_train > 0.0
            else pl.lit(0.0, dtype=pl.Float64).alias(freq_col)
        )
        freq_table = train_df.group_by(grp_cols).agg(freq_expr)
        train_out = train_out.join(freq_table, on=grp_cols, how="left").with_columns(
            pl.col(freq_col).fill_null(0.0).cast(pl.Float64)
        )
        test_out = test_out.join(freq_table, on=grp_cols, how="left").with_columns(
            pl.col(freq_col).fill_null(0.0).cast(pl.Float64)
        )
        added_cols.append(freq_col)

    sanitize_exprs = [
        pl.when(pl.col(col).is_infinite())
        .then(None)
        .otherwise(pl.col(col))
        .cast(pl.Float64)
        .alias(col)
        for col in added_cols
    ]
    train_out = train_out.with_columns(sanitize_exprs)
    test_out = test_out.with_columns(sanitize_exprs)

    return train_out, test_out, added_cols


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for A1 ablation evaluation."""
    parser = argparse.ArgumentParser(description="Run Atomic Ablation A1 (org & contract-income aggs).")
    parser.add_argument(
        "--run-name",
        type=str,
        default="exp_a1_org_aggs",
        help="MLflow run name for the ablation experiment.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load processed FE parquets, compute A1 features, and evaluate via ablation harness."""
    args = parse_args(argv)
    train_path = Path("data/processed/train_fe.parquet")
    test_path = Path("data/processed/test_fe.parquet")

    train_df = pl.read_parquet(train_path)
    test_df = pl.read_parquet(test_path)

    train_out, _, added_cols = compute_a1_features(train_df, test_df)

    evaluate_ablation_candidate(
        "A1_org_aggs",
        train_out,
        added_cols,
        run_name=args.run_name,
        output_json_path="reports/ablations/a1_org_aggs.json",
    )


if __name__ == "__main__":
    main()
