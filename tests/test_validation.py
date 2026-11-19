"""Unit tests for src/validation.py using Polars and NumPy."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.validation import (
    CVConfig,
    assign_folds,
    encode_polars_for_lgbm,
    evaluate_predictions_by_slice,
    get_cv_splits,
    run_adversarial_validation,
)


@pytest.fixture
def synthetic_df() -> pl.DataFrame:
    """Create a synthetic Polars DataFrame with imbalanced binary target and groups."""
    rng = np.random.default_rng(42)
    n_samples = 400
    target = np.zeros(n_samples, dtype=np.int32)
    target[:40] = 1
    rng.shuffle(target)

    groups = np.repeat(np.arange(40), 10)
    return pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(1000, 1000 + n_samples),
            "TARGET": target,
            "GROUP_ID": groups,
            "NUM_FEAT": rng.normal(0.0, 1.0, size=n_samples),
            "CAT_FEAT": rng.choice(["A", "B", "C", None], size=n_samples),
        }
    )


def test_get_cv_splits_stratified_kfold(synthetic_df: pl.DataFrame) -> None:
    """Verify StratifiedKFold split counts, coverage, and class stratification."""
    cfg = CVConfig(strategy="stratified_kfold", n_splits=5, random_state=42)
    splits = get_cv_splits(synthetic_df, target_col="TARGET", config=cfg)

    assert len(splits) == 5
    all_val = np.concatenate([val_idx for _, val_idx in splits])
    assert len(np.unique(all_val)) == synthetic_df.height

    y = synthetic_df["TARGET"].to_numpy()
    overall_rate = y.mean()
    for tr_idx, val_idx in splits:
        assert np.intersect1d(tr_idx, val_idx).size == 0
        assert abs(y[val_idx].mean() - overall_rate) < 0.02


def test_get_cv_splits_repeated_stratified_kfold(synthetic_df: pl.DataFrame) -> None:
    """Verify RepeatedStratifiedKFold generates n_splits * n_repeats folds."""
    cfg = CVConfig(
        strategy="repeated_stratified_kfold",
        n_splits=5,
        n_repeats=3,
        random_state=123,
    )
    splits = get_cv_splits(synthetic_df, target_col="TARGET", config=cfg)
    assert len(splits) == 15

    # First 5 folds and second 5 folds should both cover the full dataset
    first_rep_val = np.concatenate([val_idx for _, val_idx in splits[:5]])
    second_rep_val = np.concatenate([val_idx for _, val_idx in splits[5:10]])
    assert len(np.unique(first_rep_val)) == synthetic_df.height
    assert len(np.unique(second_rep_val)) == synthetic_df.height
    # Shuffling differs across repeats
    assert not np.array_equal(splits[0][1], splits[5][1])


def test_get_cv_splits_group_kfold(synthetic_df: pl.DataFrame) -> None:
    """Verify GroupKFold keeps groups strictly isolated between train and val."""
    cfg = CVConfig(strategy="group_kfold", n_splits=5, group_col="GROUP_ID")
    splits = get_cv_splits(synthetic_df, target_col="TARGET", config=cfg)
    assert len(splits) == 5

    groups = synthetic_df["GROUP_ID"].to_numpy()
    for tr_idx, val_idx in splits:
        tr_groups = set(groups[tr_idx])
        val_groups = set(groups[val_idx])
        assert tr_groups.isdisjoint(val_groups)


def test_assign_folds_balance_and_reproducibility(synthetic_df: pl.DataFrame) -> None:
    """Verify assign_folds returns reproducible int32 fold indices with balanced targets."""
    folds_1 = assign_folds(synthetic_df, target_col="TARGET", n_splits=5, random_state=42)
    folds_2 = assign_folds(synthetic_df, target_col="TARGET", n_splits=5, random_state=42)

    assert folds_1.dtype == np.int32
    assert folds_1.shape == (synthetic_df.height,)
    assert np.array_equal(folds_1, folds_2)
    assert set(np.unique(folds_1)) == {0, 1, 2, 3, 4}

    y = synthetic_df["TARGET"].to_numpy()
    for fold_idx in range(5):
        mask = folds_1 == fold_idx
        assert mask.sum() == synthetic_df.height // 5
        assert abs(y[mask].mean() - y.mean()) < 0.02


def test_evaluate_predictions_by_slice() -> None:
    """Verify slice evaluation handles nulls as 'MISSING', enforces min_count, and computes AUC."""
    rng = np.random.default_rng(7)
    n_per_group = 120
    # 3 groups: 'Cash loans' (120), None -> 'MISSING' (120), 'Rare' (30 -> filtered out)
    slice_vals = (
        ["Cash loans"] * n_per_group
        + [None] * n_per_group
        + ["Rare"] * 30
    )
    total_n = len(slice_vals)
    y_true = np.zeros(total_n, dtype=np.int32)
    y_true[:20] = 1
    y_true[n_per_group : n_per_group + 30] = 1
    y_true[2 * n_per_group : 2 * n_per_group + 5] = 1

    # Give high scores to positive examples so ROC-AUC > 0.85
    y_pred = y_true * 0.7 + rng.uniform(0.0, 0.3, size=total_n)

    df = pl.DataFrame({"NAME_CONTRACT_TYPE": slice_vals})
    metrics = evaluate_predictions_by_slice(
        df=df,
        y_true=y_true,
        y_pred=y_pred,
        slice_col="NAME_CONTRACT_TYPE",
        min_count=100,
    )

    assert len(metrics) == 2
    returned_slices = {m["slice_value"]: m for m in metrics}
    assert "Cash loans" in returned_slices
    assert "MISSING" in returned_slices
    assert "Rare" not in returned_slices

    assert returned_slices["Cash loans"]["count"] == 120
    assert returned_slices["Cash loans"]["roc_auc"] > 0.85
    assert abs(returned_slices["MISSING"]["positive_rate"] - (30 / 120)) < 1e-6


def test_encode_polars_for_lgbm_nulls_and_unseen_categories() -> None:
    """Verify deterministic category encoding maps sorted train categories to 0..K-1 and unseen/null to -1."""
    train_df = pl.DataFrame(
        {
            "num": [1.5, 2.5, None, 4.0],
            "cat_str": ["beta", "alpha", None, "beta"],
            "cat_polars": pl.Series(["X", "Y", "X", None], dtype=pl.Categorical),
        }
    )
    test_df = pl.DataFrame(
        {
            "num": [10.0, None],
            "cat_str": ["alpha", "unseen_cat"],
            "cat_polars": pl.Series([None, "Z_unseen"], dtype=pl.Categorical),
        }
    )

    x_train, x_test, feat_names, cat_idx = encode_polars_for_lgbm(
        train_df=train_df,
        test_df=test_df,
        feature_cols=["num", "cat_str", "cat_polars"],
    )

    assert feat_names == ["num", "cat_str", "cat_polars"]
    assert cat_idx == [1, 2]
    assert x_train.dtype == np.float32
    assert x_test is not None and x_test.dtype == np.float32

    # In train_df, sorted unique non-null for cat_str: ['alpha' -> 0.0, 'beta' -> 1.0], None -> -1.0
    np.testing.assert_array_equal(x_train[:, 1], np.array([1.0, 0.0, -1.0, 1.0], dtype=np.float32))
    # In test_df, 'alpha' -> 0.0, 'unseen_cat' -> -1.0
    np.testing.assert_array_equal(x_test[:, 1], np.array([0.0, -1.0], dtype=np.float32))
    # In test_df for cat_polars, both None and 'Z_unseen' -> -1.0
    np.testing.assert_array_equal(x_test[:, 2], np.array([-1.0, -1.0], dtype=np.float32))


def test_run_adversarial_validation_no_shift_and_synthetic_shift() -> None:
    """Verify adversarial validation yields ~0.5 AUC without drift and >0.85 AUC with drift."""
    rng = np.random.default_rng(101)
    n_train, n_test = 500, 500

    # 1. Identical distributions (no covariate shift)
    train_no_shift = pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(n_train),
            "TARGET": rng.integers(0, 2, size=n_train),
            "f1": rng.normal(0.0, 1.0, size=n_train),
            "f2": rng.uniform(-1.0, 1.0, size=n_train),
            "cat": rng.choice(["A", "B", "C"], size=n_train),
        }
    )
    test_no_shift = pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(n_train, n_train + n_test),
            "f1": rng.normal(0.0, 1.0, size=n_test),
            "f2": rng.uniform(-1.0, 1.0, size=n_test),
            "cat": rng.choice(["A", "B", "C"], size=n_test),
        }
    )

    res_no_shift = run_adversarial_validation(
        train_df=train_no_shift,
        test_df=test_no_shift,
        n_splits=5,
        random_state=42,
    )
    assert 0.40 <= res_no_shift["adversarial_roc_auc"] <= 0.60
    assert len(res_no_shift["fold_aucs"]) == 5

    # 2. Strong synthetic covariate shift on f1
    test_with_shift = test_no_shift.with_columns(
        (pl.col("f1") + 3.5).alias("f1")
    )
    res_shift = run_adversarial_validation(
        train_df=train_no_shift,
        test_df=test_with_shift,
        n_splits=5,
        random_state=42,
    )
    assert res_shift["adversarial_roc_auc"] > 0.85
    assert res_shift["top_drift_features"][0]["feature"] == "f1"
