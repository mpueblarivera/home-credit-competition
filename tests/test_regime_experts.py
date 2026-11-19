"""Tests for the Regime-Specific Mixture of Experts (LightGBM) on v3 features."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.models.train_regime_experts import (
    _fit_single_regime_fold,
    get_bureau_missing_ge_2_mask,
    get_employment_anom_mask,
    train_regime_expert_cv,
)
from src.validation import CVConfig, encode_polars_for_lgbm, get_cv_splits

OOF_PATH = Path("output/oof_regime_experts.parquet")
TEST_PATH = Path("output/test_regime_experts.parquet")
REPORT_PATH = Path("reports/models/regime_experts.json")

EXPECTED_OOF_ROWS = 171_202
EXPECTED_TEST_ROWS = 61_500


def test_regime_masks_polars() -> None:
    """Verify employment and bureau regime masks in Polars, including v3 null fallback."""
    df_with_anom = pl.DataFrame(
        {
            "DAYS_EMPLOYED_ANOM": [1, 0, 1, 0],
            "EXT_SOURCE_MISSING_COUNT": [0, 2, 3, 1],
        }
    )
    np.testing.assert_array_equal(
        get_employment_anom_mask(df_with_anom),
        np.array([True, False, True, False]),
    )
    np.testing.assert_array_equal(
        get_bureau_missing_ge_2_mask(df_with_anom),
        np.array([False, True, True, False]),
    )

    df_v3_nulls = pl.DataFrame(
        {
            "DAYS_EMPLOYED": [None, -1200.0, None, -45.0],
            "EXT_SOURCE_MISSING_COUNT": [2, 1, 0, 3],
        }
    )
    np.testing.assert_array_equal(
        get_employment_anom_mask(df_v3_nulls),
        np.array([True, False, True, False]),
    )


def test_fit_single_regime_fold_rejects_train_val_leakage() -> None:
    """Verify _fit_single_regime_fold raises AssertionError if tr_idx and val_idx overlap."""
    x_dummy = np.zeros((10, 2), dtype=np.float32)
    y_dummy = np.array([0, 1] * 5, dtype=np.int32)

    with pytest.raises(AssertionError, match="Data leakage detected"):
        _fit_single_regime_fold(
            x_train=x_dummy,
            y_train=y_dummy,
            tr_regime_idx=np.array([0, 1, 2, 3, 4]),
            val_regime_idx=np.array([4, 5, 6]),
            feature_names=["f1", "f2"],
            categorical_indices=[],
            params={"n_estimators": 10, "num_leaves": 4, "min_child_samples": 2, "verbose": -1},
            early_stopping_rounds=5,
            random_state=42,
            x_test_regime=None,
        )


def test_regime_routing_never_mixes_val_into_train_synthetic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify on synthetic Polars data that regime routing never mixes val_idx into tr_idx."""
    rng = np.random.default_rng(42)
    n_train = 240
    n_test = 60

    x1 = rng.normal(size=n_train)
    is_anom = rng.choice([True, False], size=n_train, p=[0.35, 0.65])
    days_employed = np.where(is_anom, np.nan, -rng.integers(30, 3000, size=n_train).astype(float))
    y = (x1 + np.where(is_anom, 0.4, -0.2) + rng.normal(scale=0.5, size=n_train) > 0).astype(
        np.int32
    )

    train_df = pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(n_train),
            "TARGET": y,
            "num_feat": x1,
            "cat_feat": rng.choice(["A", "B", "C"], size=n_train),
            "DAYS_EMPLOYED": pl.Series(days_employed).fill_nan(None),
            "EXT_SOURCE_MISSING_COUNT": rng.choice([0, 1, 2, 3], size=n_train),
        }
    )
    test_df = pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(1000, 1000 + n_test),
            "num_feat": rng.normal(size=n_test),
            "cat_feat": rng.choice(["A", "B", "D"], size=n_test),
            "DAYS_EMPLOYED": pl.Series(
                np.where(
                    rng.choice([True, False], size=n_test, p=[0.35, 0.65]),
                    np.nan,
                    -rng.integers(30, 3000, size=n_test).astype(float),
                )
            ).fill_nan(None),
            "EXT_SOURCE_MISSING_COUNT": rng.choice([0, 1, 2, 3], size=n_test),
        }
    )

    feature_cols = ["num_feat", "cat_feat", "DAYS_EMPLOYED", "EXT_SOURCE_MISSING_COUNT"]
    splits = get_cv_splits(
        train_df,
        target_col="TARGET",
        config=CVConfig(strategy="stratified_kfold", n_splits=3, random_state=42),
    )
    x_tr, x_te, feat_names, cat_idx = encode_polars_for_lgbm(train_df, test_df, feature_cols)

    regime_mask_train = get_employment_anom_mask(train_df)
    regime_mask_test = get_employment_anom_mask(test_df)

    observed_calls: list[tuple[np.ndarray, np.ndarray]] = []
    orig_fit = _fit_single_regime_fold

    def spy_fit(*args: object, **kwargs: object) -> tuple[np.ndarray, np.ndarray | None, int]:
        tr_idx_arg = kwargs["tr_regime_idx"]
        val_idx_arg = kwargs["val_regime_idx"]
        assert isinstance(tr_idx_arg, np.ndarray)
        assert isinstance(val_idx_arg, np.ndarray)
        assert np.intersect1d(tr_idx_arg, val_idx_arg).size == 0
        # Verify all indices in a call share the exact same regime boolean value
        tr_regimes = regime_mask_train[tr_idx_arg]
        val_regimes = regime_mask_train[val_idx_arg]
        assert np.all(tr_regimes == tr_regimes[0])
        if val_regimes.size > 0:
            assert np.all(val_regimes == tr_regimes[0])
        observed_calls.append((tr_idx_arg, val_idx_arg))
        return orig_fit(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("src.models.train_regime_experts._fit_single_regime_fold", spy_fit)

    small_params = {"n_estimators": 25, "num_leaves": 7, "min_child_samples": 5, "verbose": -1}
    large_params = {"n_estimators": 25, "num_leaves": 7, "min_child_samples": 5, "verbose": -1}
    res = train_regime_expert_cv(
        x_train=x_tr,
        y_train=y,
        splits=splits,
        regime_mask_train=regime_mask_train,
        feature_names=feat_names,
        categorical_indices=cat_idx,
        x_test=x_te,
        regime_mask_test=regime_mask_test,
        small_regime_params=small_params,
        large_regime_params=large_params,
        early_stopping_rounds=10,
        seed=42,
    )

    assert len(observed_calls) == 6  # 3 folds * 2 regimes
    assert res["oof_preds"].shape == (n_train,)
    assert res["test_preds"].shape == (n_test,)
    assert np.all(np.isfinite(res["oof_preds"]))
    assert np.all(np.isfinite(res["test_preds"]))
    assert 0.5 < res["oof_roc_auc"] <= 1.0


def test_oof_regime_experts_parquet_valid() -> None:
    """Validate OOF parquet exists, has 171,202 rows, no nulls, and probs in (0, 1)."""
    assert OOF_PATH.is_file(), f"Missing OOF parquet: {OOF_PATH}"
    df = pl.read_parquet(OOF_PATH)

    assert df.height == EXPECTED_OOF_ROWS
    assert df.columns == [
        "SK_ID_CURR",
        "TARGET",
        "pred_regime_employed",
        "pred_regime_bureau",
    ]
    assert df.null_count().sum_horizontal().item() == 0

    for col in ("pred_regime_employed", "pred_regime_bureau"):
        preds = df[col].to_numpy()
        assert np.all(np.isfinite(preds))
        assert float(np.min(preds)) > 0.0
        assert float(np.max(preds)) < 1.0


def test_test_regime_experts_parquet_valid() -> None:
    """Validate Test parquet exists, has 61,500 rows, no nulls, and probs in (0, 1)."""
    assert TEST_PATH.is_file(), f"Missing Test parquet: {TEST_PATH}"
    df = pl.read_parquet(TEST_PATH)

    assert df.height == EXPECTED_TEST_ROWS
    assert df.columns == [
        "SK_ID_CURR",
        "pred_regime_employed",
        "pred_regime_bureau",
    ]
    assert df.null_count().sum_horizontal().item() == 0

    for col in ("pred_regime_employed", "pred_regime_bureau"):
        preds = df[col].to_numpy()
        assert np.all(np.isfinite(preds))
        assert float(np.min(preds)) > 0.0
        assert float(np.max(preds)) < 1.0


def test_regime_experts_report_valid() -> None:
    """Validate JSON report exists and contains required metrics, SHA-256, and comparisons."""
    assert REPORT_PATH.is_file(), f"Missing report JSON: {REPORT_PATH}"
    payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    assert "train_fe_v3_sha256" in payload["datasets"]
    assert "test_fe_v3_sha256" in payload["datasets"]

    emp = payload["experts"]["regime_employed"]
    bur = payload["experts"]["regime_bureau"]

    assert 0.5 < emp["global_oof_roc_auc"] < 1.0
    assert 0.5 < emp["slice_days_employed_anom_1_auc"] < 1.0
    assert 0.5 < bur["global_oof_roc_auc"] < 1.0
    assert 0.5 < bur["slice_ext_missing_ge_2_auc"] < 1.0
    assert len(emp["fold_roc_aucs"]) == 5
    assert len(bur["fold_roc_aucs"]) == 5

    refs = payload["reference_global_models"]
    assert "lgbm_optuna" in refs
    assert "xgb_optuna" in refs
