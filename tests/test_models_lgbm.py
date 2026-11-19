"""Tests for LightGBM Optuna tuning outputs and helper functions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import optuna
import polars as pl

from src.models.train_lgbm_optuna import suggest_lgbm_params, train_lgbm_cv
from src.validation import CVConfig, encode_polars_for_lgbm, get_cv_splits

OOF_PATH = Path("output/oof_lgbm_optuna.parquet")
TEST_PATH = Path("output/test_lgbm_optuna.parquet")
REPORT_PATH = Path("reports/models/lgbm_optuna.json")

EXPECTED_OOF_ROWS = 171_202
EXPECTED_TEST_ROWS = 61_500


def test_oof_lgbm_optuna_parquet_valid() -> None:
    """Validate OOF predictions parquet exists, has 171,202 rows, no nulls, and probs in (0, 1)."""
    assert OOF_PATH.is_file(), f"Missing OOF parquet: {OOF_PATH}"
    df = pl.read_parquet(OOF_PATH)

    assert df.height == EXPECTED_OOF_ROWS
    assert df.columns == ["SK_ID_CURR", "TARGET", "pred_lgbm"]
    assert df.null_count().sum_horizontal().item() == 0

    preds = df["pred_lgbm"].to_numpy()
    assert np.all(np.isfinite(preds))
    assert float(np.min(preds)) > 0.0
    assert float(np.max(preds)) < 1.0


def test_test_lgbm_optuna_parquet_valid() -> None:
    """Validate Test predictions parquet exists, has 61,500 rows, no nulls, and probs in (0, 1)."""
    assert TEST_PATH.is_file(), f"Missing Test parquet: {TEST_PATH}"
    df = pl.read_parquet(TEST_PATH)

    assert df.height == EXPECTED_TEST_ROWS
    assert df.columns == ["SK_ID_CURR", "pred_lgbm"]
    assert df.null_count().sum_horizontal().item() == 0

    preds = df["pred_lgbm"].to_numpy()
    assert np.all(np.isfinite(preds))
    assert float(np.min(preds)) > 0.0
    assert float(np.max(preds)) < 1.0


def test_lgbm_optuna_report_valid() -> None:
    """Validate JSON report exists and contains required tuning and CV metrics."""
    assert REPORT_PATH.is_file(), f"Missing report JSON: {REPORT_PATH}"
    payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    assert 0.5 < payload["oof_roc_auc"] < 1.0
    assert len(payload["fold_roc_aucs"]) == 5
    assert "best_params" in payload
    for key in (
        "num_leaves",
        "min_child_samples",
        "colsample_bytree",
        "subsample",
        "reg_alpha",
        "reg_lambda",
        "max_bin",
    ):
        assert key in payload["best_params"]
    assert "train_fe_v2_sha256" in payload["datasets"]
    assert "test_fe_v2_sha256" in payload["datasets"]


def test_train_lgbm_cv_synthetic() -> None:
    """Verify suggest_lgbm_params and train_lgbm_cv work end-to-end on synthetic Polars data."""
    rng = np.random.default_rng(42)
    n_train = 120
    n_test = 30
    x1 = rng.normal(size=n_train)
    y = (x1 + rng.normal(scale=0.5, size=n_train) > 0).astype(np.int32)

    train_df = pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(n_train),
            "TARGET": y,
            "num_feat": x1,
            "cat_feat": rng.choice(["A", "B", "C"], size=n_train),
        }
    )
    test_df = pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(1000, 1000 + n_test),
            "num_feat": rng.normal(size=n_test),
            "cat_feat": rng.choice(["A", "B", "D"], size=n_test),
        }
    )

    splits = get_cv_splits(
        train_df,
        target_col="TARGET",
        config=CVConfig(strategy="stratified_kfold", n_splits=3, random_state=42),
    )
    x_tr, x_te, feat_names, cat_idx = encode_polars_for_lgbm(
        train_df, test_df, ["num_feat", "cat_feat"]
    )

    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    params = suggest_lgbm_params(trial)
    params["num_leaves"] = 7
    params["min_child_samples"] = 5

    res = train_lgbm_cv(
        x_train=x_tr,
        y_train=y,
        splits=splits,
        feature_names=feat_names,
        categorical_indices=cat_idx,
        params=params,
        x_test=x_te,
        learning_rate=0.1,
        n_estimators=20,
        early_stopping_rounds=5,
        seed=42,
        n_jobs=1,
    )

    assert len(res["fold_roc_aucs"]) == 3
    assert res["oof_preds"].shape == (n_train,)
    assert res["test_preds"] is not None
    assert res["test_preds"].shape == (n_test,)
    assert 0.0 < res["oof_roc_auc"] <= 1.0
