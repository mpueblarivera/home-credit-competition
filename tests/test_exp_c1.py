"""Tests for atomic ablation C1 (credit physics & profile fingerprint features)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.exp_c1_credit_profiles import (
    C1_FEATURE_NAMES,
    C1_FLOAT_FEATURES,
    C1_INT_FEATURES,
    compute_credit_profile_features,
)


def _sample_train_and_test() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Create deterministic Polars train/test DataFrames covering physics, snapping, and profiles."""
    train_df = pl.DataFrame(
        {
            "SK_ID_CURR": [101, 102, 103, 104, 105],
            "TARGET": [0, 1, 0, 1, 0],
            "AMT_GOODS_PRICE": [12000.0, 10000.0, 24000.0, -1e-6, 100.0],
            "AMT_CREDIT": [10000.0, 12000.0, 24000.0, 100.0, -1e-6],
            "AMT_ANNUITY": [1000.0, 1100.0, 800.0, 500.0, 500.0],
            "CREDIT_TO_ANNUITY_RATIO": [10.0, 11.5, 35.0, 58.0, 24.0],
            "DAYS_BIRTH": [-12000.0, -12000.0, -15000.0, -18000.0, -19000.0],
            "CODE_GENDER": ["F", "F", "M", "F", "M"],
            "REGION_POPULATION_RELATIVE": [0.02, 0.02, 0.01, 0.03, 0.04],
            "AMT_INCOME_TOTAL": [50000.0, 50000.0, 80000.0, 90000.0, 70000.0],
            "DAYS_ID_PUBLISH": [-1000.0, -2000.0, -3000.0, -4000.0, -5000.0],
            "DAYS_REGISTRATION": [-500.0, -600.0, -700.0, -800.0, -900.0],
        }
    )

    # Row 0 matches train row 0 on both PROFILE_EXACT and DEMO_FIN.
    # Row 1 matches train row 1 on DEMO_FIN only (different DAYS_ID_PUBLISH).
    test_df = pl.DataFrame(
        {
            "SK_ID_CURR": [201, 202],
            "AMT_GOODS_PRICE": [18000.0, 6000.0],
            "AMT_CREDIT": [18000.0, 6000.0],
            "AMT_ANNUITY": [1000.0, 1050.0],
            "CREDIT_TO_ANNUITY_RATIO": [18.0, 6.5],
            "DAYS_BIRTH": [-12000.0, -12000.0],
            "CODE_GENDER": ["F", "F"],
            "REGION_POPULATION_RELATIVE": [0.02, 0.02],
            "AMT_INCOME_TOTAL": [50000.0, 50000.0],
            "DAYS_ID_PUBLISH": [-1000.0, -9999.0],
            "DAYS_REGISTRATION": [-500.0, -600.0],
        }
    )
    return train_df, test_df


def test_compute_credit_profile_features_exact_values_and_dtypes() -> None:
    """Verify exact Polars calculations, dtypes, and combined profile counts."""
    train_df, test_df = _sample_train_and_test()
    train_out, test_out, added_cols = compute_credit_profile_features(train_df, test_df)

    assert added_cols == C1_FEATURE_NAMES
    assert len(added_cols) == 10
    for col in added_cols:
        assert col in train_out.columns
        assert col in test_out.columns

    assert train_out.schema["CREDIT_GT_GOODS_FLAG"] == pl.Int8
    assert test_out.schema["CREDIT_GT_GOODS_FLAG"] == pl.Int8
    for col in ("PROFILE_EXACT_COUNT", "DEMO_FIN_COUNT"):
        assert train_out.schema[col] == pl.Int64
        assert test_out.schema[col] == pl.Int64
    for col in C1_FLOAT_FEATURES:
        assert train_out.schema[col] == pl.Float64
        assert test_out.schema[col] == pl.Float64
    for col in C1_INT_FEATURES:
        assert col in added_cols

    # Row 0: AMT_GOODS_PRICE=12000, AMT_CREDIT=10000, AMT_ANNUITY=1000, RATIO=10.0 -> nearest=12.0
    row0 = train_out.row(0, named=True)
    assert np.isclose(row0["DOWN_PAYMENT_AMT"], 2000.0)
    assert np.isclose(row0["DOWN_PAYMENT_RATIO"], 2000.0 / (12000.0 + 1e-6))
    assert row0["CREDIT_GT_GOODS_FLAG"] == 0
    assert np.isclose(row0["IMPLIED_TERM_MONTHS"], 10.0)
    assert np.isclose(row0["NEAREST_STD_TERM"], 12.0)
    assert np.isclose(row0["DIST_TO_STD_TERM"], 2.0)
    assert np.isclose(
        row0["IMPLIED_TOTAL_INTEREST_RATE"],
        (1000.0 * 10.0 - 10000.0) / (10000.0 + 1e-6),
    )
    assert np.isclose(
        row0["IMPLIED_MONTHLY_SURCHARGE"],
        (1000.0 - (10000.0 / 12.0)) / (10000.0 + 1e-6),
    )
    # Profile exact: train row 0 + test row 0 => 2
    assert row0["PROFILE_EXACT_COUNT"] == 2
    # Demo fin: train rows 0,1 + test rows 0,1 => 4
    assert row0["DEMO_FIN_COUNT"] == 4

    # Row 1: AMT_CREDIT > AMT_GOODS_PRICE -> flag=1, ratio=11.5 -> nearest=12.0
    row1 = train_out.row(1, named=True)
    assert row1["CREDIT_GT_GOODS_FLAG"] == 1
    assert np.isclose(row1["NEAREST_STD_TERM"], 12.0)
    assert np.isclose(row1["DIST_TO_STD_TERM"], 0.5)
    assert row1["PROFILE_EXACT_COUNT"] == 1
    assert row1["DEMO_FIN_COUNT"] == 4

    # Row 2: ratio=35.0 -> nearest=36.0
    row2 = train_out.row(2, named=True)
    assert np.isclose(row2["NEAREST_STD_TERM"], 36.0)
    assert row2["PROFILE_EXACT_COUNT"] == 1
    assert row2["DEMO_FIN_COUNT"] == 1

    # Test row 0: ratio=18.0 -> nearest=18.0, dist=0.0
    test_row0 = test_out.row(0, named=True)
    assert np.isclose(test_row0["NEAREST_STD_TERM"], 18.0)
    assert np.isclose(test_row0["DIST_TO_STD_TERM"], 0.0)
    assert test_row0["PROFILE_EXACT_COUNT"] == 2
    assert test_row0["DEMO_FIN_COUNT"] == 4


def test_compute_credit_profile_features_sanitizes_infinities() -> None:
    """Verify divisions by zero producing +/-inf are sanitized to null."""
    train_df, test_df = _sample_train_and_test()
    train_out, test_out, _ = compute_credit_profile_features(train_df, test_df)

    for df_out in (train_out, test_out):
        for col in C1_FLOAT_FEATURES:
            inf_count = int(df_out[col].is_infinite().sum())
            assert inf_count == 0, f"Column {col} contains {inf_count} infinite values"

    # Train row 3 has AMT_GOODS_PRICE == -1e-6 -> div by 0 -> -inf -> None
    assert train_out["DOWN_PAYMENT_RATIO"][3] is None
    # Train row 4 has AMT_CREDIT == -1e-6 -> div by 0 -> +inf -> None
    assert train_out["IMPLIED_TOTAL_INTEREST_RATE"][4] is None
    assert train_out["IMPLIED_MONTHLY_SURCHARGE"][4] is None


def test_profile_counts_do_not_use_target() -> None:
    """Verify profile fingerprint counts are completely invariant to TARGET values."""
    train_df, test_df = _sample_train_and_test()
    train_flipped = train_df.with_columns((1 - pl.col("TARGET")).alias("TARGET"))
    train_no_target = train_df.drop("TARGET")

    tr_orig, te_orig, _ = compute_credit_profile_features(train_df, test_df)
    tr_flip, te_flip, _ = compute_credit_profile_features(train_flipped, test_df)
    tr_notgt, te_notgt, _ = compute_credit_profile_features(train_no_target, test_df)

    for col in ("PROFILE_EXACT_COUNT", "DEMO_FIN_COUNT"):
        assert tr_orig[col].to_list() == tr_flip[col].to_list()
        assert tr_orig[col].to_list() == tr_notgt[col].to_list()
        assert te_orig[col].to_list() == te_flip[col].to_list()
        assert te_orig[col].to_list() == te_notgt[col].to_list()


def test_c1_report_json_exists_and_valid() -> None:
    """Verify reports/ablations/c1_credit_profiles.json exists and conforms to schema."""
    report_path = Path("reports/ablations/c1_credit_profiles.json")
    if not report_path.is_file():
        pytest.fail(f"Expected ablation report at {report_path}, but file does not exist.")

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload.get("experiment_id") == "C1_credit_profiles"
    assert isinstance(payload.get("oof_roc_auc"), float)
    assert isinstance(payload.get("delta_oof_auc"), float)
    assert isinstance(payload.get("promoted"), bool)
    assert payload.get("verdict") in {"PROMOTED", "REJECTED"}
    assert payload.get("added_features") == C1_FEATURE_NAMES
    assert np.isclose(payload["baseline_benchmark"]["oof_roc_auc"], 0.759841)
