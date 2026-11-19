"""Unit and integration tests for src/eda.py and reports/eda_summary.md using Polars and pytest."""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eda import (
    ANOMALY_DAYS_EMPLOYED,
    audit_categorical_distributions,
    audit_days_employed_anomaly,
    compute_missing_values_audit,
    compute_quantitative_summary,
    compute_target_balance,
    compute_univariate_predictive_power,
    parse_args,
)
from src.utils.mlflow_tracking import compute_file_sha256


def test_raw_parquet_datasets_exist_and_shapes() -> None:
    """Verify data/raw/train.parquet and data/raw/test.parquet exist and match expected shapes."""
    train_pq = PROJECT_ROOT / "data" / "raw" / "train.parquet"
    test_pq = PROJECT_ROOT / "data" / "raw" / "test.parquet"
    sub_pq = PROJECT_ROOT / "data" / "raw" / "sample_submission.parquet"

    assert train_pq.is_file() and train_pq.stat().st_size > 0
    assert test_pq.is_file() and test_pq.stat().st_size > 0
    assert sub_pq.is_file() and sub_pq.stat().st_size > 0

    train_df = pl.read_parquet(train_pq)
    test_df = pl.read_parquet(test_pq)

    assert train_df.shape == (171202, 34)
    assert test_df.shape == (61500, 33)
    assert "TARGET" in train_df.columns
    assert "TARGET" not in test_df.columns


def test_eda_summary_report_contains_hashes_and_key_tables() -> None:
    """Verify reports/eda_summary.md exists and includes SHA-256 hashes and required sections."""
    report_file = PROJECT_ROOT / "reports" / "eda_summary.md"
    assert report_file.is_file() and report_file.stat().st_size > 0

    content = report_file.read_text(encoding="utf-8")
    train_sha = compute_file_sha256(PROJECT_ROOT / "data" / "raw" / "train.parquet")
    test_sha = compute_file_sha256(PROJECT_ROOT / "data" / "raw" / "test.parquet")

    assert train_sha in content
    assert test_sha in content
    assert "171202x34" in content
    assert "61500x33" in content
    assert "## 1. Dataset Versioning & Target Class Balance" in content
    assert "## 2. Missing Values Audit (Train vs Test)" in content
    assert "## 3. Anomaly & Outlier Audit" in content
    assert "## 4. Univariate Predictive Power Ranking" in content
    assert "## 5. Adversarial Validation" in content
    assert "## 6. Technical Feature Engineering Specification for Phase 3" in content
    assert "365243" in content
    assert "EXT_SOURCE_3" in content


def test_audit_functions_detect_days_employed_anomaly_and_metrics() -> None:
    """Verify Polars audit functions accurately detect DAYS_EMPLOYED == 365243 and target stats."""
    train_df = pl.read_parquet(PROJECT_ROOT / "data" / "raw" / "train.parquet")
    test_df = pl.read_parquet(PROJECT_ROOT / "data" / "raw" / "test.parquet")

    target_info = compute_target_balance(train_df)
    assert target_info["total_rows"] == 171202
    assert target_info["target_positive_count"] == 13821
    assert abs(float(target_info["target_positive_rate"]) - (13821 / 171202)) < 1e-8

    anom_info = audit_days_employed_anomaly(train_df, test_df)
    assert anom_info["anomaly_value"] == ANOMALY_DAYS_EMPLOYED
    assert anom_info["train_anomaly_count"] == 30898
    assert anom_info["test_anomaly_count"] == 10565
    assert abs(anom_info["train_anomaly_pct"] - 18.047686) < 1e-3
    assert abs(anom_info["test_anomaly_pct"] - 17.178862) < 1e-3
    assert anom_info["train_anomaly_target_rate"] < anom_info["train_regular_target_rate"]

    missing_df = compute_missing_values_audit(train_df, test_df)
    assert missing_df.height == 33
    top_missing_col = missing_df.row(0, named=True)["column"]
    assert top_missing_col == "EXT_SOURCE_1"

    quant_df = compute_quantitative_summary(train_df)
    assert quant_df.height == 11
    assert "DAYS_BIRTH" in quant_df["column"].to_list()

    cat_full, cat_rare = audit_categorical_distributions(train_df, test_df)
    assert cat_full.height > 0
    assert cat_rare.height > 0
    rare_pairs = set(zip(cat_rare["column"].to_list(), cat_rare["category"].to_list(), strict=False))
    assert ("CODE_GENDER", "XNA") in rare_pairs
    assert ("NAME_FAMILY_STATUS", "Unknown") in rare_pairs

    univ_df = compute_univariate_predictive_power(train_df)
    assert univ_df.height == 25  # 24 numeric features + DAYS_EMPLOYED_CLEAN
    top_features = univ_df.head(3)["feature"].to_list()
    assert set(top_features) == {"EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"}


def test_parse_args_defaults() -> None:
    """Verify CLI parser defaults match specification."""
    args = parse_args([])
    assert args.run_name == "eda_v1"
    assert args.input_dir == "input"
    assert args.raw_dir == "data/raw"


def test_no_loose_png_files_in_repository() -> None:
    """Verify zero loose .png files exist in the repository root or depth <= 2."""
    loose_pngs: list[Path] = list(PROJECT_ROOT.glob("*.png"))
    for path in PROJECT_ROOT.glob("*/*.png"):
        if path.parts[-2] not in {"mlruns", "mlartifacts", ".venv"}:
            loose_pngs.append(path)
    assert loose_pngs == [], f"Found unexpected loose PNG files: {loose_pngs}"
