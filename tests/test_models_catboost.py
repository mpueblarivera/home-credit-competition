"""Unit and contract tests for src/models/train_catboost_optuna.py and CatBoost outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train_catboost_optuna import parse_args, prepare_catboost_matrices


def test_parse_args_defaults() -> None:
    """Verify CLI parser defaults match specification."""
    args = parse_args([])
    assert args.run_name == "catboost_optuna_v2"
    assert args.n_trials == 25
    assert args.n_splits == 5
    assert args.seed == 42


def test_no_pandas_import() -> None:
    """Verify train_catboost_optuna.py does not import or use pandas."""
    src_text = (PROJECT_ROOT / "src" / "models" / "train_catboost_optuna.py").read_text(
        encoding="utf-8"
    )
    assert "import pandas" not in src_text
    assert "from pandas" not in src_text


def test_prepare_catboost_matrices() -> None:
    """Verify Polars-to-NumPy matrix preparation and missing categorical handling."""
    train_df = pl.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3],
            "TARGET": [0, 1, 0],
            "num_feat": [1.5, None, 3.0],
            "str_feat": ["A", None, "B"],
            "cat_feat": pl.Series(["X", "Y", None], dtype=pl.Categorical),
        }
    )
    test_df = pl.DataFrame(
        {
            "SK_ID_CURR": [10, 11],
            "num_feat": [2.0, 4.0],
            "str_feat": [None, "A"],
            "cat_feat": pl.Series(["X", None], dtype=pl.Categorical),
        }
    )

    x_train, x_test, feat_cols, cat_indices = prepare_catboost_matrices(train_df, test_df)
    assert x_test is not None
    assert feat_cols == ["num_feat", "str_feat", "cat_feat"]
    assert cat_indices == [1, 2]
    assert x_train.shape == (3, 3)
    assert x_test.shape == (2, 3)
    assert x_train[1, 1] == "__MISSING__"
    assert x_train[2, 2] == "__MISSING__"
    assert x_test[0, 1] == "__MISSING__"
    assert x_test[1, 2] == "__MISSING__"


def test_oof_catboost_parquet_contract() -> None:
    """Verify output/oof_catboost_optuna.parquet has 171,202 rows, no nulls, and valid probs."""
    oof_path = PROJECT_ROOT / "output" / "oof_catboost_optuna.parquet"
    assert oof_path.is_file() and oof_path.stat().st_size > 0

    oof_df = pl.read_parquet(oof_path)
    assert oof_df.shape == (171202, 3)
    assert oof_df.columns == ["SK_ID_CURR", "TARGET", "pred_catboost"]

    for col in oof_df.columns:
        assert int(oof_df[col].null_count()) == 0

    preds = oof_df["pred_catboost"].to_numpy()
    assert int(np.isnan(preds).sum()) == 0
    assert bool(np.all((preds > 0.0) & (preds < 1.0)))


def test_test_catboost_parquet_contract() -> None:
    """Verify output/test_catboost_optuna.parquet has 61,500 rows, no nulls, and valid probs."""
    test_path = PROJECT_ROOT / "output" / "test_catboost_optuna.parquet"
    assert test_path.is_file() and test_path.stat().st_size > 0

    test_df = pl.read_parquet(test_path)
    assert test_df.shape == (61500, 2)
    assert test_df.columns == ["SK_ID_CURR", "pred_catboost"]

    for col in test_df.columns:
        assert int(test_df[col].null_count()) == 0

    preds = test_df["pred_catboost"].to_numpy()
    assert int(np.isnan(preds).sum()) == 0
    assert bool(np.all((preds > 0.0) & (preds < 1.0)))


def test_catboost_report_json_contract() -> None:
    """Verify reports/models/catboost_optuna.json contains required metrics and metadata."""
    report_path = PROJECT_ROOT / "reports" / "models" / "catboost_optuna.json"
    assert report_path.is_file() and report_path.stat().st_size > 0

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["model_family"] == "catboost"
    assert payload["n_train_rows"] == 171202
    assert payload["n_test_rows"] == 61500
    assert 0.5 < float(payload["oof_roc_auc"]) < 1.0
    assert len(payload["fold_roc_aucs"]) == 5
    assert isinstance(payload["best_params"], dict)
    assert len(payload["train_sha256"]) == 64
    assert len(payload["test_sha256"]) == 64
