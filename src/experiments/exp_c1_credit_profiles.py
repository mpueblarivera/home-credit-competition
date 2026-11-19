"""Atomic ablation C1: Credit physics & profile fingerprint features (v2 -> v3)."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import mlflow
import polars as pl

from src.experiments.ablation_harness import evaluate_ablation_candidate
from src.utils.mlflow_tracking import init_mlflow_run, log_dataset_version

V2_BENCHMARK_OOF_ROC_AUC: float = 0.759841
V2_BENCHMARK_STD_FOLD_ROC_AUC: float = 0.003595
C1_PROMOTION_MIN_DELTA_AUC: float = 0.0001
_FLOAT_TOL: float = 1e-12

STANDARD_TERMS: tuple[float, ...] = (6.0, 12.0, 18.0, 24.0, 36.0, 48.0, 60.0)

PROFILE_KEY_COLS: list[str] = [
    "DAYS_BIRTH",
    "CODE_GENDER",
    "REGION_POPULATION_RELATIVE",
    "AMT_INCOME_TOTAL",
    "DAYS_ID_PUBLISH",
    "DAYS_REGISTRATION",
]

PROFILE_EXACT_KEYS: list[str] = [
    "DAYS_BIRTH",
    "DAYS_ID_PUBLISH",
    "DAYS_REGISTRATION",
]

DEMO_FIN_KEYS: list[str] = [
    "DAYS_BIRTH",
    "CODE_GENDER",
    "REGION_POPULATION_RELATIVE",
    "AMT_INCOME_TOTAL",
]

C1_FLOAT_FEATURES: list[str] = [
    "DOWN_PAYMENT_AMT",
    "DOWN_PAYMENT_RATIO",
    "IMPLIED_TERM_MONTHS",
    "NEAREST_STD_TERM",
    "DIST_TO_STD_TERM",
    "IMPLIED_TOTAL_INTEREST_RATE",
    "IMPLIED_MONTHLY_SURCHARGE",
]

C1_INT_FEATURES: list[str] = [
    "CREDIT_GT_GOODS_FLAG",
    "PROFILE_EXACT_COUNT",
    "DEMO_FIN_COUNT",
]

C1_FEATURE_NAMES: list[str] = [
    "DOWN_PAYMENT_AMT",
    "DOWN_PAYMENT_RATIO",
    "CREDIT_GT_GOODS_FLAG",
    "IMPLIED_TERM_MONTHS",
    "NEAREST_STD_TERM",
    "DIST_TO_STD_TERM",
    "IMPLIED_TOTAL_INTEREST_RATE",
    "IMPLIED_MONTHLY_SURCHARGE",
    "PROFILE_EXACT_COUNT",
    "DEMO_FIN_COUNT",
]


def _nearest_std_term_expr(col_name: str = "CREDIT_TO_ANNUITY_RATIO") -> pl.Expr:
    """Snap a term-in-months expression to the nearest standard term in {6,12,18,24,36,48,60}."""
    term = pl.col(col_name)
    return (
        pl.when(term.is_null() | term.is_nan())
        .then(None)
        .when(term <= 9.0)
        .then(6.0)
        .when(term <= 15.0)
        .then(12.0)
        .when(term <= 21.0)
        .then(18.0)
        .when(term <= 30.0)
        .then(24.0)
        .when(term <= 42.0)
        .then(36.0)
        .when(term <= 54.0)
        .then(48.0)
        .otherwise(60.0)
        .cast(pl.Float64)
        .alias("NEAREST_STD_TERM")
    )


def _apply_credit_physics(df: pl.DataFrame) -> pl.DataFrame:
    """Compute credit physics features on a single Polars DataFrame."""
    stage1 = df.with_columns(
        [
            (pl.col("AMT_GOODS_PRICE") - pl.col("AMT_CREDIT")).alias("DOWN_PAYMENT_AMT"),
            (
                (pl.col("AMT_GOODS_PRICE") - pl.col("AMT_CREDIT"))
                / (pl.col("AMT_GOODS_PRICE") + 1e-6)
            ).alias("DOWN_PAYMENT_RATIO"),
            (pl.col("AMT_CREDIT") > pl.col("AMT_GOODS_PRICE"))
            .cast(pl.Int8)
            .alias("CREDIT_GT_GOODS_FLAG"),
            pl.col("CREDIT_TO_ANNUITY_RATIO").cast(pl.Float64).alias("IMPLIED_TERM_MONTHS"),
            _nearest_std_term_expr("CREDIT_TO_ANNUITY_RATIO"),
            (
                (pl.col("AMT_ANNUITY") * pl.col("CREDIT_TO_ANNUITY_RATIO") - pl.col("AMT_CREDIT"))
                / (pl.col("AMT_CREDIT") + 1e-6)
            ).alias("IMPLIED_TOTAL_INTEREST_RATE"),
        ]
    )

    return stage1.with_columns(
        [
            (pl.col("CREDIT_TO_ANNUITY_RATIO") - pl.col("NEAREST_STD_TERM"))
            .abs()
            .alias("DIST_TO_STD_TERM"),
            (
                (pl.col("AMT_ANNUITY") - (pl.col("AMT_CREDIT") / pl.col("NEAREST_STD_TERM")))
                / (pl.col("AMT_CREDIT") + 1e-6)
            ).alias("IMPLIED_MONTHLY_SURCHARGE"),
        ]
    )


def _sanitize_infinities(df: pl.DataFrame, float_cols: list[str]) -> pl.DataFrame:
    """Replace +/-inf values in float columns with null."""
    sanitize_exprs = [
        pl.when(pl.col(col).is_infinite()).then(None).otherwise(pl.col(col)).alias(col)
        for col in float_cols
    ]
    return df.with_columns(sanitize_exprs)


def compute_credit_profile_features(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """Add credit physics and target-free recurring profile fingerprint features to train and test."""
    required_credit_cols = {
        "AMT_GOODS_PRICE",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "CREDIT_TO_ANNUITY_RATIO",
    }
    required_all = required_credit_cols | set(PROFILE_KEY_COLS)
    for name, frame in (("train_df", train_df), ("test_df", test_df)):
        missing = sorted(required_all - set(frame.columns))
        if missing:
            raise ValueError(f"{name} missing required columns: {missing}")

    # Target-free universe concatenation using strictly the 6 profile key columns.
    combined_keys = pl.concat(
        [train_df.select(PROFILE_KEY_COLS), test_df.select(PROFILE_KEY_COLS)],
        how="vertical",
    )

    profile_exact_counts = (
        combined_keys.group_by(PROFILE_EXACT_KEYS)
        .len()
        .rename({"len": "PROFILE_EXACT_COUNT"})
        .with_columns(pl.col("PROFILE_EXACT_COUNT").cast(pl.Int64))
    )
    demo_fin_counts = (
        combined_keys.group_by(DEMO_FIN_KEYS)
        .len()
        .rename({"len": "DEMO_FIN_COUNT"})
        .with_columns(pl.col("DEMO_FIN_COUNT").cast(pl.Int64))
    )

    train_out = _apply_credit_physics(train_df)
    test_out = _apply_credit_physics(test_df)

    train_out = train_out.join(
        profile_exact_counts,
        on=PROFILE_EXACT_KEYS,
        how="left",
        maintain_order="left",
    ).join(
        demo_fin_counts,
        on=DEMO_FIN_KEYS,
        how="left",
        maintain_order="left",
    )

    test_out = test_out.join(
        profile_exact_counts,
        on=PROFILE_EXACT_KEYS,
        how="left",
        maintain_order="left",
    ).join(
        demo_fin_counts,
        on=DEMO_FIN_KEYS,
        how="left",
        maintain_order="left",
    )

    train_out = _sanitize_infinities(train_out, C1_FLOAT_FEATURES)
    test_out = _sanitize_infinities(test_out, C1_FLOAT_FEATURES)

    return train_out, test_out, list(C1_FEATURE_NAMES)


def _decide_c1_promotion(delta_oof_auc: float, delta_std: float) -> tuple[bool, str]:
    """Apply C1 promotion rule: delta_oof_auc >= 0.0001 or (delta_oof_auc >= 0 and delta_std < 0)."""
    promoted = (delta_oof_auc >= C1_PROMOTION_MIN_DELTA_AUC - _FLOAT_TOL) or (
        delta_oof_auc >= -_FLOAT_TOL and delta_std < -_FLOAT_TOL
    )
    verdict = "PROMOTED" if promoted else "REJECTED"
    return promoted, verdict


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the C1 credit profiles ablation experiment."""
    parser = argparse.ArgumentParser(
        description="Run atomic ablation C1 (credit physics & profile fingerprints)."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="exp_c1_credit_profiles",
        help="MLflow run name for the ablation experiment.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Load v2 datasets, compute C1 features, evaluate via harness, and materialize v3."""
    args = _parse_args(argv)
    train_v2_path = Path("data/processed/train_fe_v2.parquet")
    test_v2_path = Path("data/processed/test_fe_v2.parquet")
    train_v3_path = Path("data/processed/train_fe_v3.parquet")
    test_v3_path = Path("data/processed/test_fe_v3.parquet")
    report_path = Path("reports/ablations/c1_credit_profiles.json")

    train_df = pl.read_parquet(train_v2_path)
    test_df = pl.read_parquet(test_v2_path)

    t0 = time.perf_counter()
    train_out, test_out, added_cols = compute_credit_profile_features(train_df, test_df)
    fe_elapsed = time.perf_counter() - t0
    print(f"Computed C1 features ({len(added_cols)} cols) in {fe_elapsed:.2f}s")

    benchmark_payload = {
        "oof_roc_auc": V2_BENCHMARK_OOF_ROC_AUC,
        "std_fold_roc_auc": V2_BENCHMARK_STD_FOLD_ROC_AUC,
    }
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", encoding="utf-8", delete=True
    ) as tmp_bench:
        tmp_bench.write(json.dumps(benchmark_payload))
        tmp_bench.flush()

        result = evaluate_ablation_candidate(
            experiment_id="C1_credit_profiles",
            train_candidate=train_out,
            added_features=added_cols,
            run_name=args.run_name,
            baseline_metrics_path=tmp_bench.name,
            output_json_path=report_path,
            reference_train_path=train_v2_path,
        )

    promoted, verdict = _decide_c1_promotion(
        delta_oof_auc=float(result["delta_oof_auc"]),
        delta_std=float(result["delta_std"]),
    )

    report_json = json.loads(report_path.read_text(encoding="utf-8"))
    report_json["promoted"] = promoted
    report_json["verdict"] = verdict
    report_json["baseline_benchmark"]["source"] = "data/processed/train_fe_v2.parquet"
    report_path.write_text(json.dumps(report_json, indent=2), encoding="utf-8")

    train_v3_path.parent.mkdir(parents=True, exist_ok=True)
    if promoted:
        train_out.write_parquet(train_v3_path)
        test_out.write_parquet(test_v3_path)
        v3_train_df = train_out
        v3_test_df = test_out
    else:
        shutil.copy2(train_v2_path, train_v3_path)
        shutil.copy2(test_v2_path, test_v3_path)
        v3_train_df = train_df
        v3_test_df = test_df

    with init_mlflow_run(
        run_name=f"{args.run_name}_v3_materialization",
        tags={"verdict": verdict, "experiment_id": "C1_credit_profiles"},
    ):
        train_meta = log_dataset_version(
            df=v3_train_df,
            file_path=train_v3_path,
            dataset_name="train_fe_v3",
        )
        test_meta = log_dataset_version(
            df=v3_test_df,
            file_path=test_v3_path,
            dataset_name="test_fe_v3",
        )
        mlflow.log_params(
            {
                "promoted": promoted,
                "verdict": verdict,
                "v3_source": "c1_features" if promoted else "v2_exact_copy",
            }
        )
        mlflow.log_artifact(str(report_path))

    print(
        f"C1_credit_profiles finished: oof_roc_auc={result['oof_roc_auc']:.6f}, "
        f"delta_oof_auc={result['delta_oof_auc']:+.6f}, verdict={verdict}, "
        f"train_v3_sha256={train_meta['train_fe_v3_sha256']}, "
        f"test_v3_sha256={test_meta['test_fe_v3_sha256']}"
    )

    result["promoted"] = promoted
    result["verdict"] = verdict
    return result


if __name__ == "__main__":
    main()
