"""Tests for Tabular MLP OOF pipeline, synthetic end-to-end run, and output artifacts."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train_mlp_oof import run_pipeline, select_numeric_features

OOF_PATH = PROJECT_ROOT / "output" / "oof_mlp.parquet"
TEST_PATH = PROJECT_ROOT / "output" / "test_mlp.parquet"
REPORT_PATH = PROJECT_ROOT / "reports" / "models" / "mlp_oof.json"
SCRIPT_PATH = PROJECT_ROOT / "src" / "models" / "train_mlp_oof.py"


def test_no_pandas_in_train_mlp_oof() -> None:
    """Verify src/models/train_mlp_oof.py uses Polars/NumPy and never imports pandas."""
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_modules.append(node.module)
    assert all("pandas" not in mod for mod in imported_modules)


def test_synthetic_mlp_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify select_numeric_features and run_pipeline end-to-end on synthetic Polars data."""
    rng = np.random.default_rng(42)
    n_train = 300
    n_test = 80

    x1_tr = rng.normal(size=n_train)
    x2_tr = rng.normal(size=n_train)
    x1_tr[::15] = np.nan
    logits = 1.5 * np.nan_to_num(x1_tr, nan=0.0) - 1.0 * x2_tr
    y_tr = (logits + rng.normal(scale=0.5, size=n_train) > 0.0).astype(np.int32)

    train_df = pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(1, n_train + 1, dtype=np.int64),
            "TARGET": y_tr,
            "num_feat_1": x1_tr,
            "num_feat_2": x2_tr,
            "oof_te_freq": rng.uniform(0.01, 0.3, size=n_train),
            "raw_cat": ["A" if i % 2 == 0 else "B" for i in range(n_train)],
        }
    )
    test_df = pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(10_000, 10_000 + n_test, dtype=np.int64),
            "num_feat_1": rng.normal(size=n_test),
            "num_feat_2": rng.normal(size=n_test),
            "oof_te_freq": rng.uniform(0.01, 0.3, size=n_test),
            "raw_cat": ["A" if i % 3 == 0 else "B" for i in range(n_test)],
        }
    )

    selected = select_numeric_features(train_df, test_df)
    assert selected == ["num_feat_1", "num_feat_2", "oof_te_freq"]

    train_pq = tmp_path / "train.parquet"
    test_pq = tmp_path / "test.parquet"
    oof_pq = tmp_path / "oof_mlp.parquet"
    sub_pq = tmp_path / "test_mlp.parquet"
    report_json = tmp_path / "mlp_oof.json"
    mlflow_db = tmp_path / "mlflow.db"

    train_df.write_parquet(train_pq)
    test_df.write_parquet(test_pq)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{mlflow_db}")

    report = run_pipeline(
        run_name="test_mlp_synthetic",
        seed=42,
        train_path=train_pq,
        test_path=test_pq,
        oof_path=oof_pq,
        sub_path=sub_pq,
        report_path=report_json,
    )

    assert oof_pq.is_file()
    assert sub_pq.is_file()
    assert report_json.is_file()

    oof_out = pl.read_parquet(oof_pq)
    sub_out = pl.read_parquet(sub_pq)
    assert oof_out.height == n_train
    assert oof_out.columns == ["SK_ID_CURR", "TARGET", "pred_mlp"]
    assert sub_out.height == n_test
    assert sub_out.columns == ["SK_ID_CURR", "pred_mlp"]
    assert all(oof_out[c].null_count() == 0 for c in oof_out.columns)
    assert all(sub_out[c].null_count() == 0 for c in sub_out.columns)

    oof_preds = oof_out["pred_mlp"].to_numpy()
    sub_preds = sub_out["pred_mlp"].to_numpy()
    assert np.all(np.isfinite(oof_preds)) and float(oof_preds.min()) > 0.0 and float(oof_preds.max()) < 1.0
    assert np.all(np.isfinite(sub_preds)) and float(sub_preds.min()) > 0.0 and float(sub_preds.max()) < 1.0
    assert report["n_features"] == 3
    assert len(report["fold_roc_aucs"]) == 5
    assert report["mlp_oof_roc_auc"] > 0.7


def test_oof_mlp_parquet() -> None:
    """Verify OOF parquet exists, has 171,202 rows, no nulls, and probabilities in (0, 1)."""
    assert OOF_PATH.is_file(), f"Missing OOF parquet: {OOF_PATH}"
    df = pl.read_parquet(OOF_PATH)

    assert df.height == 171_202
    assert df.columns == ["SK_ID_CURR", "TARGET", "pred_mlp"]
    assert all(df[col].null_count() == 0 for col in df.columns)

    preds = df["pred_mlp"].to_numpy()
    assert np.all(np.isfinite(preds))
    assert float(preds.min()) > 0.0
    assert float(preds.max()) < 1.0


def test_test_mlp_parquet() -> None:
    """Verify test parquet exists, has 61,500 rows, no nulls, and probabilities in (0, 1)."""
    assert TEST_PATH.is_file(), f"Missing test parquet: {TEST_PATH}"
    df = pl.read_parquet(TEST_PATH)

    assert df.height == 61_500
    assert df.columns == ["SK_ID_CURR", "pred_mlp"]
    assert all(df[col].null_count() == 0 for col in df.columns)

    preds = df["pred_mlp"].to_numpy()
    assert np.all(np.isfinite(preds))
    assert float(preds.min()) > 0.0
    assert float(preds.max()) < 1.0


def test_mlp_oof_report_json() -> None:
    """Verify mlp_oof.json report schema, dataset hashes, and OOF ROC-AUC consistency."""
    assert REPORT_PATH.is_file(), f"Missing report JSON: {REPORT_PATH}"
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    assert report["model_family"] == "mlp"
    assert len(report["fold_roc_aucs"]) == 5
    assert "train_fe_v3_sha256" in report["datasets"]["train_fe_v3"]
    assert "test_fe_v3_sha256" in report["datasets"]["test_fe_v3"]

    oof_df = pl.read_parquet(OOF_PATH)
    computed_auc = float(
        roc_auc_score(oof_df["TARGET"].to_numpy(), oof_df["pred_mlp"].to_numpy())
    )
    assert abs(report["mlp_oof_roc_auc"] - computed_auc) < 1e-6
