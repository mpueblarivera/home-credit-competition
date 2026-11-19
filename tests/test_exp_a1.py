"""Tests for Atomic Ablation A1 (src/experiments/exp_a1_org_aggs.py)."""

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

from src.experiments.exp_a1_org_aggs import compute_a1_features


def _make_synthetic_frames(test_shift: float = 0.0) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build deterministic Polars train/test DataFrames for A1 leakage and schema tests."""
    train_df = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3, 4],
            "TARGET": [0, 1, 0, 1],
            "ORGANIZATION_TYPE": ["OrgA", "OrgA", "OrgB", "OrgB"],
            "NAME_CONTRACT_TYPE": ["Cash", "Cash", "Revolving", "Cash"],
            "NAME_INCOME_TYPE": ["Working", "Working", "Pensioner", "Working"],
            "CODE_GENDER": ["F", "F", "M", "F"],
            "NAME_EDUCATION_TYPE": ["Higher", "Higher", "Secondary", "Secondary"],
            "EXT_SOURCE_MEAN": [0.2, 0.4, 0.6, 0.8],
            "EXT_SOURCE_2": [0.1, 0.3, 0.5, 0.7],
            "CREDIT_TO_ANNUITY_RATIO": [10.0, 20.0, 30.0, 40.0],
            "AMT_INCOME_TOTAL": [100_000.0, 200_000.0, 150_000.0, 250_000.0],
        }
    )

    test_df = pl.DataFrame(
        {
            "SK_ID_CURR": [101, 102],
            "ORGANIZATION_TYPE": ["OrgA", "UnseenOrg"],
            "NAME_CONTRACT_TYPE": ["Cash", "Cash"],
            "NAME_INCOME_TYPE": ["Working", "UnseenIncome"],
            "CODE_GENDER": ["F", "XNA"],
            "NAME_EDUCATION_TYPE": ["Higher", "Academic"],
            "EXT_SOURCE_MEAN": [0.5 + test_shift, 0.9],
            "EXT_SOURCE_2": [0.2 + test_shift, 0.4],
            "CREDIT_TO_ANNUITY_RATIO": [15.0 + test_shift, 25.0],
            "AMT_INCOME_TOTAL": [120_000.0 + test_shift, 300_000.0],
        }
    )
    return train_df, test_df


def test_compute_a1_features_fit_only_on_train_zero_leakage() -> None:
    """Group statistics and frequencies must be fitted strictly on train_df without test leakage."""
    train_a, test_a = _make_synthetic_frames(test_shift=0.0)
    train_b, test_b = _make_synthetic_frames(test_shift=10_000.0)

    train_out_a, test_out_a, added_a = compute_a1_features(train_a, test_a)
    train_out_b, _, added_b = compute_a1_features(train_b, test_b)

    assert added_a == added_b
    for col in added_a:
        np.testing.assert_allclose(
            train_out_a[col].to_numpy(),
            train_out_b[col].to_numpy(),
            equal_nan=True,
        )

    # In train_df, OrgA has EXT_SOURCE_MEAN = [0.2, 0.4] -> mean=0.3, std=sqrt(0.02)
    expected_mean = 0.3
    expected_std = float(np.std([0.2, 0.4], ddof=1))
    assert test_out_a["EXT_SOURCE_MEAN_DIFF_ORG"][0] == pytest.approx(0.5 - expected_mean)
    assert test_out_a["EXT_SOURCE_MEAN_ZSCORE_ORG"][0] == pytest.approx(
        (0.5 - expected_mean) / (expected_std + 1e-6)
    )

    # Unseen ORG in test_df gets null for DIFF/ZSCORE
    assert test_out_a["EXT_SOURCE_MEAN_DIFF_ORG"][1] is None
    assert test_out_a["EXT_SOURCE_MEAN_ZSCORE_ORG"][1] is None

    # Pair frequencies: (Cash, Working) appears 3/4 times in train_df; unseen gets 0.0
    assert test_out_a["FREQ_CONT_INC"][0] == pytest.approx(0.75)
    assert test_out_a["FREQ_CONT_INC"][1] == pytest.approx(0.0)

    # (F, Higher) appears 2/4 times in train_df; unseen gets 0.0
    assert test_out_a["FREQ_GEN_EDU"][0] == pytest.approx(0.5)
    assert test_out_a["FREQ_GEN_EDU"][1] == pytest.approx(0.0)


def test_compute_a1_features_columns_identical_and_sanitizes_inf() -> None:
    """Train and test must receive identical added_cols with no infinities or temp columns."""
    train_df, test_df = _make_synthetic_frames(test_shift=0.0)
    test_df = test_df.with_columns(
        pl.when(pl.col("SK_ID_CURR") == 101)
        .then(float("inf"))
        .otherwise(pl.col("AMT_INCOME_TOTAL"))
        .alias("AMT_INCOME_TOTAL")
    )

    train_out, test_out, added_cols = compute_a1_features(train_df, test_df)

    assert len(added_cols) == 18
    assert set(train_out.columns) - set(train_df.columns) == set(added_cols)
    assert set(test_out.columns) - set(test_df.columns) == set(added_cols)
    assert not any(c.startswith("__tmp_") for c in train_out.columns)
    assert not any(c.startswith("__tmp_") for c in test_out.columns)

    for col in added_cols:
        assert train_out.schema[col] == pl.Float64
        assert test_out.schema[col] == pl.Float64
        assert int(train_out[col].is_infinite().sum()) == 0
        assert int(test_out[col].is_infinite().sum()) == 0

    assert test_out["AMT_INCOME_TOTAL_DIFF_ORG"][0] is None
    assert test_out["AMT_INCOME_TOTAL_ZSCORE_ORG"][0] is None


def test_a1_report_json_contains_verdict_and_delta_oof_auc() -> None:
    """Verify the generated ablation report JSON has required verdict and delta_oof_auc fields."""
    report_path = PROJECT_ROOT / "reports" / "ablations" / "a1_org_aggs.json"
    assert report_path.is_file(), f"Expected report at {report_path}"
    payload = json.loads(report_path.read_text(encoding="utf-8"))

    assert payload["experiment_id"] == "A1_org_aggs"
    assert payload["verdict"] in {"PROMOTED", "REJECTED"}
    assert isinstance(payload["delta_oof_auc"], float)
    assert isinstance(payload["oof_roc_auc"], float)
