"""Tests for XGBoost Optuna pipeline, OOF/test prediction parquets, and report JSON."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OOF_PATH = PROJECT_ROOT / "output" / "oof_xgb_optuna.parquet"
TEST_PATH = PROJECT_ROOT / "output" / "test_xgb_optuna.parquet"
REPORT_PATH = PROJECT_ROOT / "reports" / "models" / "xgb_optuna.json"
SCRIPT_PATH = PROJECT_ROOT / "src" / "models" / "train_xgb_optuna.py"


def test_no_pandas_in_train_xgb_optuna() -> None:
    """Verify src/models/train_xgb_optuna.py uses Polars/NumPy and never imports pandas."""
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_modules.append(node.module)
    assert all("pandas" not in mod for mod in imported_modules)


def test_oof_xgb_optuna_parquet() -> None:
    """Verify OOF parquet exists, has 171,202 rows, no nulls, and probabilities in (0, 1)."""
    assert OOF_PATH.is_file(), f"Missing OOF parquet: {OOF_PATH}"
    df = pl.read_parquet(OOF_PATH)

    assert df.height == 171_202
    assert df.columns == ["SK_ID_CURR", "TARGET", "pred_xgb"]
    assert all(df[col].null_count() == 0 for col in df.columns)

    preds = df["pred_xgb"].to_numpy()
    assert np.all(np.isfinite(preds))
    assert float(preds.min()) > 0.0
    assert float(preds.max()) < 1.0


def test_test_xgb_optuna_parquet() -> None:
    """Verify test parquet exists, has 61,500 rows, no nulls, and probabilities in (0, 1)."""
    assert TEST_PATH.is_file(), f"Missing test parquet: {TEST_PATH}"
    df = pl.read_parquet(TEST_PATH)

    assert df.height == 61_500
    assert df.columns == ["SK_ID_CURR", "pred_xgb"]
    assert all(df[col].null_count() == 0 for col in df.columns)

    preds = df["pred_xgb"].to_numpy()
    assert np.all(np.isfinite(preds))
    assert float(preds.min()) > 0.0
    assert float(preds.max()) < 1.0


def test_xgb_optuna_report_json() -> None:
    """Verify xgb_optuna.json report schema, dataset hashes, and OOF ROC-AUC consistency."""
    assert REPORT_PATH.is_file(), f"Missing report JSON: {REPORT_PATH}"
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    assert report["model_family"] == "xgboost"
    assert len(report["fold_roc_aucs"]) == 5
    assert "best_params" in report
    assert "train_fe_v2_sha256" in report["datasets"]["train_fe_v2"]
    assert "test_fe_v2_sha256" in report["datasets"]["test_fe_v2"]

    oof_df = pl.read_parquet(OOF_PATH)
    computed_auc = float(
        roc_auc_score(oof_df["TARGET"].to_numpy(), oof_df["pred_xgb"].to_numpy())
    )
    assert abs(report["oof_roc_auc"] - computed_auc) < 1e-6
