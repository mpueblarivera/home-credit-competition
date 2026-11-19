"""Tests for v3 retraining runner and LightGBM v3 outputs."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import polars as pl

from src.models import retrain_v3_best

OOF_PATH = Path("output/oof_lgbm_v3.parquet")
TEST_PATH = Path("output/test_lgbm_v3.parquet")
REPORT_PATH = Path("reports/models/lgbm_v3.json")
MODULE_PATH = Path("src/models/retrain_v3_best.py")

EXPECTED_OOF_ROWS = 171_202
EXPECTED_TEST_ROWS = 61_500


def test_oof_lgbm_v3_parquet_valid() -> None:
    """Validate LightGBM v3 OOF parquet has 171,202 rows, 0 nulls, and probs in (0, 1)."""
    assert OOF_PATH.is_file(), f"Missing OOF parquet: {OOF_PATH}"
    df = pl.read_parquet(OOF_PATH)

    assert df.height == EXPECTED_OOF_ROWS
    assert df.columns == ["SK_ID_CURR", "TARGET", "pred_lgbm"]
    assert df.null_count().sum_horizontal().item() == 0

    preds = df["pred_lgbm"].to_numpy()
    assert np.all(np.isfinite(preds))
    assert float(np.min(preds)) > 0.0
    assert float(np.max(preds)) < 1.0


def test_test_lgbm_v3_parquet_valid() -> None:
    """Validate LightGBM v3 test parquet has 61,500 rows, 0 nulls, and probs in (0, 1)."""
    assert TEST_PATH.is_file(), f"Missing Test parquet: {TEST_PATH}"
    df = pl.read_parquet(TEST_PATH)

    assert df.height == EXPECTED_TEST_ROWS
    assert df.columns == ["SK_ID_CURR", "pred_lgbm"]
    assert df.null_count().sum_horizontal().item() == 0

    preds = df["pred_lgbm"].to_numpy()
    assert np.all(np.isfinite(preds))
    assert float(np.min(preds)) > 0.0
    assert float(np.max(preds)) < 1.0


def test_lgbm_v3_report_valid() -> None:
    """Validate LightGBM v3 JSON report contains required metrics, params, and dataset metadata."""
    assert REPORT_PATH.is_file(), f"Missing report JSON: {REPORT_PATH}"
    payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    assert payload["model_family"] == "lightgbm"
    assert 0.5 < payload["oof_roc_auc"] < 1.0
    assert len(payload["fold_roc_aucs"]) == 5
    assert "std_fold_roc_auc" in payload
    assert "delta_vs_v2_optuna" in payload
    assert "best_params" in payload
    assert "train_fe_v3_sha256" in payload["datasets"]
    assert "test_fe_v3_sha256" in payload["datasets"]


def test_no_pandas_in_retrain_v3_best() -> None:
    """Ensure src/models/retrain_v3_best.py does not import or use pandas."""
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("pandas"), f"Forbidden pandas import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith("pandas"), f"Forbidden pandas import: {node.module}"
    assert "pd" not in retrain_v3_best.__dict__


def test_parse_args_defaults() -> None:
    """Verify CLI argument parsing defaults and overrides."""
    args = retrain_v3_best.parse_args(["--family", "lightgbm"])
    assert args.family == "lightgbm"
    assert args.run_name is None
    assert args.seed == 42
    assert args.n_splits == 5

    custom = retrain_v3_best.parse_args(
        ["--family", "xgboost", "--run-name", "xgb_custom", "--seed", "7", "--n-splits", "3"]
    )
    assert custom.family == "xgboost"
    assert custom.run_name == "xgb_custom"
    assert custom.seed == 7
    assert custom.n_splits == 3
