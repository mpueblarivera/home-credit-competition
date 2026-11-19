"""Tests for the orthogonal No-EXT_SOURCE LightGBM expert."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.models.train_no_ext_expert import (
    EXT_FORBIDDEN_SUBSTRINGS,
    compute_slice_auc_missing_ge_2,
    select_no_ext_features,
    train_no_ext_cv,
)
from src.validation import CVConfig, encode_polars_for_lgbm, get_cv_splits

OOF_PATH = Path("output/oof_no_ext_expert.parquet")
TEST_PATH = Path("output/test_no_ext_expert.parquet")
REPORT_PATH = Path("reports/models/no_ext_expert.json")

EXPECTED_OOF_ROWS = 171_202
EXPECTED_TEST_ROWS = 61_500


def test_select_no_ext_features_excludes_all_ext_columns() -> None:
    """Verify all EXT_SOURCE and EXT_MEAN columns are excluded from training features."""
    columns = [
        "SK_ID_CURR",
        "TARGET",
        "AMT_CREDIT",
        "AGE_YEARS",
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
        "EXT_SOURCE_MEAN",
        "EXT_SOURCE_MISSING_COUNT",
        "EXT_MEAN_div_CREDIT_ANNUITY",
        "GRP_INC_TYPE_EXT_SOURCE_MEAN_MEAN",
        "EXT_SOURCE_1_IMPUTED",
        "NAME_INCOME_TYPE",
    ]
    feature_cols, excluded_ext = select_no_ext_features(columns)

    assert feature_cols == ["AMT_CREDIT", "AGE_YEARS", "NAME_INCOME_TYPE"]
    assert len(excluded_ext) == 8
    for col in feature_cols:
        assert not any(sub in col for sub in EXT_FORBIDDEN_SUBSTRINGS)


def test_train_no_ext_cv_rejects_ext_feature_leakage() -> None:
    """Verify train_no_ext_cv raises AssertionError if an EXT_SOURCE/EXT_MEAN column leaks."""
    x_dummy = np.zeros((10, 2), dtype=np.float32)
    y_dummy = np.array([0, 1] * 5, dtype=np.int32)
    splits = [(np.arange(8), np.arange(8, 10))]

    with pytest.raises(AssertionError, match="External bureau column"):
        train_no_ext_cv(
            x_train=x_dummy,
            y_train=y_dummy,
            splits=splits,
            feature_names=["AMT_CREDIT", "EXT_SOURCE_2"],
            categorical_indices=[],
        )

    with pytest.raises(AssertionError, match="External bureau column"):
        train_no_ext_cv(
            x_train=x_dummy,
            y_train=y_dummy,
            splits=splits,
            feature_names=["AMT_CREDIT", "EXT_MEAN_x_AGE"],
            categorical_indices=[],
        )


def test_oof_no_ext_expert_parquet_valid() -> None:
    """Validate OOF parquet exists, has 171,202 rows, no nulls, and probs in (0, 1)."""
    assert OOF_PATH.is_file(), f"Missing OOF parquet: {OOF_PATH}"
    df = pl.read_parquet(OOF_PATH)

    assert df.height == EXPECTED_OOF_ROWS
    assert df.columns == ["SK_ID_CURR", "TARGET", "pred_no_ext"]
    assert df.null_count().sum_horizontal().item() == 0

    preds = df["pred_no_ext"].to_numpy()
    assert np.all(np.isfinite(preds))
    assert float(np.min(preds)) > 0.0
    assert float(np.max(preds)) < 1.0


def test_test_no_ext_expert_parquet_valid() -> None:
    """Validate Test parquet exists, has 61,500 rows, no nulls, and probs in (0, 1)."""
    assert TEST_PATH.is_file(), f"Missing Test parquet: {TEST_PATH}"
    df = pl.read_parquet(TEST_PATH)

    assert df.height == EXPECTED_TEST_ROWS
    assert df.columns == ["SK_ID_CURR", "pred_no_ext"]
    assert df.null_count().sum_horizontal().item() == 0

    preds = df["pred_no_ext"].to_numpy()
    assert np.all(np.isfinite(preds))
    assert float(np.min(preds)) > 0.0
    assert float(np.max(preds)) < 1.0


def test_no_ext_expert_report_valid() -> None:
    """Validate JSON report exists and contains required metrics, SHA-256, and top 15 features."""
    assert REPORT_PATH.is_file(), f"Missing report JSON: {REPORT_PATH}"
    payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    assert 0.5 < payload["no_ext_oof_roc_auc"] < 1.0
    assert 0.5 < payload["slice_auc_missing_ge_2"] < 1.0
    assert len(payload["fold_roc_aucs"]) == 5
    assert "train_fe_v3_sha256" in payload["datasets"]
    assert "test_fe_v3_sha256" in payload["datasets"]
    assert payload["feature_selection"]["excluded_ext_feature_count"] > 0

    top_15 = payload["top_15_features"]
    assert len(top_15) == 15
    for item in top_15:
        feat = item["feature"]
        assert not any(sub in feat for sub in EXT_FORBIDDEN_SUBSTRINGS)


def test_train_no_ext_cv_synthetic() -> None:
    """Verify train_no_ext_cv and slice AUC computation work end-to-end on synthetic Polars data."""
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
            "EXT_SOURCE_1": rng.uniform(size=n_train),
            "EXT_SOURCE_MISSING_COUNT": rng.choice([0, 1, 2, 3], size=n_train),
        }
    )
    test_df = pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(1000, 1000 + n_test),
            "num_feat": rng.normal(size=n_test),
            "cat_feat": rng.choice(["A", "B", "D"], size=n_test),
            "EXT_SOURCE_1": rng.uniform(size=n_test),
            "EXT_SOURCE_MISSING_COUNT": rng.choice([0, 1, 2, 3], size=n_test),
        }
    )

    feature_cols, excluded = select_no_ext_features(train_df.columns)
    assert feature_cols == ["num_feat", "cat_feat"]
    assert excluded == ["EXT_SOURCE_1", "EXT_SOURCE_MISSING_COUNT"]

    splits = get_cv_splits(
        train_df,
        target_col="TARGET",
        config=CVConfig(strategy="stratified_kfold", n_splits=3, random_state=42),
    )
    x_tr, x_te, feat_names, cat_idx = encode_polars_for_lgbm(train_df, test_df, feature_cols)

    res = train_no_ext_cv(
        x_train=x_tr,
        y_train=y,
        splits=splits,
        feature_names=feat_names,
        categorical_indices=cat_idx,
        x_test=x_te,
        params={"n_estimators": 30, "num_leaves": 7, "min_child_samples": 5},
        early_stopping_rounds=10,
        seed=42,
    )

    assert res["oof_preds"].shape == (n_train,)
    assert res["test_preds"].shape == (n_test,)
    assert 0.5 < res["no_ext_oof_roc_auc"] <= 1.0
    assert len(res["top_15_features"]) == 2

    slice_auc, slice_count = compute_slice_auc_missing_ge_2(train_df, y, res["oof_preds"])
    assert slice_count > 0
    assert 0.0 <= slice_auc <= 1.0
