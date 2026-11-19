"""Tests for atomic ablation A2 (external divergences, payment & regional signals)."""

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

from src.experiments.exp_a2_ext_div_signals import (
    A2_FEATURE_NAMES,
    A2_FLOAT_FEATURES,
    A2_INT_FEATURES,
    compute_a2_features,
)


def _sample_frame() -> pl.DataFrame:
    """Create a deterministic Polars DataFrame covering normal, rounding, and edge cases."""
    return pl.DataFrame(
        {
            "SK_ID_CURR": [1001, 1002, 1003],
            "EXT_SOURCE_1": [0.8, 0.2, 0.5],
            "EXT_SOURCE_2": [0.6, 0.5, 0.4],
            "EXT_SOURCE_3": [0.3, 0.7, 0.4],
            "EXT_SOURCE_MEAN": [0.566667, 0.466667, 0.433333],
            "CREDIT_TO_INCOME_RATIO": [2.0, -1e-3, 4.0],
            "ANNUITY_TO_INCOME_RATIO": [0.1, 0.2, -1e-3],
            "AMT_ANNUITY": [1000.0, 1250.0, 500.0],
            "AMT_CREDIT": [10000.0, 15500.0, 0.0],
            "AMT_GOODS_PRICE": [9000.0, 15200.0, 3000.0],
            "AMT_INCOME_TOTAL": [50000.0, 60000.0, 40000.0],
            "REGION_POPULATION_RELATIVE": [0.02, 0.015, 0.01],
        }
    )


def test_compute_a2_features_exact_values_and_dtypes() -> None:
    """Verify exact Polars calculations and dtypes for all 12 A2 features."""
    train_df = _sample_frame()
    test_df = _sample_frame().with_columns((pl.col("SK_ID_CURR") + 1000).alias("SK_ID_CURR"))

    train_out, test_out, added_cols = compute_a2_features(train_df, test_df)

    assert added_cols == A2_FEATURE_NAMES
    assert len(added_cols) == 12
    for col in added_cols:
        assert col in train_out.columns
        assert col in test_out.columns

    for col in A2_INT_FEATURES:
        assert train_out.schema[col] == pl.Int8
        assert test_out.schema[col] == pl.Int8

    # Row 0 exact checks
    row0 = train_out.row(0, named=True)
    assert np.isclose(row0["EXT_DIFF_2_3"], 0.6 - 0.3)
    assert np.isclose(row0["EXT_DIFF_1_2"], 0.8 - 0.6)
    assert np.isclose(row0["EXT_DIFF_1_3"], 0.8 - 0.3)
    assert np.isclose(row0["EXT_ABS_DIFF_2_3"], 0.3)
    assert np.isclose(row0["EXT_MEAN_div_CREDIT_INCOME"], 0.566667 / (2.0 + 1e-3))
    assert np.isclose(row0["EXT_MEAN_div_ANNUITY_INCOME"], 0.566667 / (0.1 + 1e-3))
    assert np.isclose(row0["PAYMENT_RATE"], 1000.0 / 10000.0)
    assert row0["CREDIT_MOD_1000_FLAG"] == 1
    assert row0["GOODS_MOD_1000_FLAG"] == 1
    assert row0["ANNUITY_MOD_100_FLAG"] == 1
    assert np.isclose(row0["REGIONAL_PURCHASING_POWER"], 50000.0 * 0.02)
    assert np.isclose(row0["CREDIT_TO_REG_POP"], 10000.0 * 0.02)

    # Row 1: negative diff and non-divisible rounding flags
    row1 = train_out.row(1, named=True)
    assert np.isclose(row1["EXT_DIFF_2_3"], -0.2)
    assert np.isclose(row1["EXT_ABS_DIFF_2_3"], 0.2)
    assert row1["CREDIT_MOD_1000_FLAG"] == 0
    assert row1["GOODS_MOD_1000_FLAG"] == 0
    assert row1["ANNUITY_MOD_100_FLAG"] == 0


def test_compute_a2_features_sanitizes_infinities() -> None:
    """Verify that divisions by zero producing +/-inf are sanitized to null."""
    train_df = _sample_frame()
    test_df = _sample_frame()

    train_out, test_out, _ = compute_a2_features(train_df, test_df)

    for df_out in (train_out, test_out):
        for col in A2_FLOAT_FEATURES:
            inf_count = int(df_out[col].is_infinite().sum())
            assert inf_count == 0, f"Column {col} contains {inf_count} infinite values"

    # Row 1 has CREDIT_TO_INCOME_RATIO == -1e-3 -> div by 0 -> sanitized to None
    assert train_out["EXT_MEAN_div_CREDIT_INCOME"][1] is None
    # Row 2 has ANNUITY_TO_INCOME_RATIO == -1e-3 and AMT_CREDIT == 0.0 -> sanitized to None
    assert train_out["EXT_MEAN_div_ANNUITY_INCOME"][2] is None
    assert train_out["PAYMENT_RATE"][2] is None


def test_a2_report_json_exists_and_valid() -> None:
    """Verify that reports/ablations/a2_ext_div_signals.json exists and has valid schema."""
    report_path = Path("reports/ablations/a2_ext_div_signals.json")
    if not report_path.is_file():
        pytest.fail(f"Expected ablation report at {report_path}, but file does not exist.")

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload.get("experiment_id") == "A2_ext_div_signals"
    assert isinstance(payload.get("oof_roc_auc"), float)
    assert isinstance(payload.get("delta_oof_auc"), float)
    assert payload.get("verdict") in {"PROMOTED", "REJECTED"}
    assert payload.get("added_features") == A2_FEATURE_NAMES
