"""Tests for Phase 5 multi-family ensembling, linear diversity experiment, and submission."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from src.ensemble import (
    BASELINE_OOF_ROC_AUC,
    compute_spearman_correlation_matrix,
    evaluate_gbdt_ensembles,
    train_linear_oof_cv,
)
from src.train_baseline import validate_submission_against_sample
from src.validation import CVConfig, get_cv_splits

SUBMISSION_PATH = Path("output/submission.csv")
SAMPLE_SUBMISSION_PATH = Path("data/raw/sample_submission.parquet")
METRICS_PATH = Path("reports/ensemble_metrics.json")
SUMMARY_PATH = Path("reports/ensemble_summary.md")
OOF_LINEAR_PATH = Path("output/oof_linear.parquet")
TEST_LINEAR_PATH = Path("output/test_linear.parquet")


def test_submission_contract() -> None:
    """Verify output/submission.csv satisfies the Kaggle/Omnicampus contract."""
    assert SUBMISSION_PATH.is_file(), f"Missing submission: {SUBMISSION_PATH}"
    stats = validate_submission_against_sample(
        submission_path=SUBMISSION_PATH,
        sample_submission_parquet_path=SAMPLE_SUBMISSION_PATH,
        expected_rows=61500,
    )
    assert stats["rows"] == 61500
    assert stats["cols"] == 2
    assert stats["null_count"] == 0
    assert stats["nan_count"] == 0
    assert 0.0 < stats["min_prob"] < stats["max_prob"] < 1.0


def test_ensemble_metrics_beats_baseline_and_documents_linear() -> None:
    """Verify ensemble_metrics.json beats 0.758333 and documents the linear experiment."""
    assert METRICS_PATH.is_file(), f"Missing metrics JSON: {METRICS_PATH}"
    payload = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    assert payload["final_oof_roc_auc"] > BASELINE_OOF_ROC_AUC
    assert payload["lift_vs_ml01_baseline"] > 0.0
    assert payload["gbdt_ensemble"]["gbdt_ensemble_oof_auc"] > BASELINE_OOF_ROC_AUC

    lin_exp = payload["linear_experiment"]
    assert 0.5 < lin_exp["linear_oof_auc"] < 1.0
    assert 0.5 < lin_exp["ensemble_4m_oof_auc"] < 1.0
    assert lin_exp["status"] in ("promoted", "discarded_non_official")
    assert isinstance(payload["champion_decision"]["linear_promoted"], bool)

    if payload["champion_decision"]["linear_promoted"]:
        assert lin_exp["status"] == "promoted"
        assert payload["final_oof_roc_auc"] == lin_exp["ensemble_4m_oof_auc"]
    else:
        assert lin_exp["status"] == "discarded_non_official"
        assert payload["final_oof_roc_auc"] == payload["gbdt_ensemble"]["gbdt_ensemble_oof_auc"]


def test_ensemble_summary_and_linear_parquets_exist() -> None:
    """Verify ensemble_summary.md and linear OOF/test parquets are valid."""
    assert SUMMARY_PATH.is_file() and SUMMARY_PATH.stat().st_size > 0

    oof_df = pl.read_parquet(OOF_LINEAR_PATH)
    assert oof_df.height == 171202
    assert oof_df.columns == ["SK_ID_CURR", "TARGET", "pred_linear"]
    assert oof_df.null_count().sum_horizontal().item() == 0

    test_df = pl.read_parquet(TEST_LINEAR_PATH)
    assert test_df.height == 61500
    assert test_df.columns == ["SK_ID_CURR", "pred_linear"]
    assert test_df.null_count().sum_horizontal().item() == 0


def test_no_loose_png_files() -> None:
    """Verify zero loose PNG files exist in root or immediate subdirectories."""
    root = Path(".")
    loose_pngs = [
        p
        for p in root.glob("*.png")
        if p.is_file()
    ] + [
        p
        for p in root.glob("*/*.png")
        if p.is_file()
    ]
    assert loose_pngs == [], f"Found loose PNG files: {loose_pngs}"


def test_ensemble_helpers_synthetic() -> None:
    """Unit test Spearman correlation, 3-model OOF ensembling, and linear CV on synthetic data."""
    rng = np.random.default_rng(42)
    n_train = 150
    n_test = 40
    x1 = rng.normal(size=n_train)
    x2 = rng.normal(size=n_train)
    y = (0.7 * x1 + 0.5 * x2 + rng.normal(scale=0.4, size=n_train) > 0).astype(np.int32)

    train_df = pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(n_train),
            "TARGET": y,
            "f1": x1,
            "f2": x2,
            "cat": rng.choice(["A", "B"], size=n_train),
        }
    )
    test_df = pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(1000, 1000 + n_test),
            "f1": rng.normal(size=n_test),
            "f2": rng.normal(size=n_test),
            "cat": rng.choice(["A", "B"], size=n_test),
        }
    )
    splits = get_cv_splits(
        train_df,
        target_col="TARGET",
        config=CVConfig(strategy="stratified_kfold", n_splits=3, random_state=42),
    )

    p1 = 1.0 / (1.0 + np.exp(-(x1 + rng.normal(scale=0.2, size=n_train))))
    p2 = 1.0 / (1.0 + np.exp(-(x2 + rng.normal(scale=0.2, size=n_train))))
    p3 = 1.0 / (1.0 + np.exp(-(0.5 * x1 + 0.5 * x2 + rng.normal(scale=0.2, size=n_train))))
    oof_m = np.column_stack([p1, p2, p3])
    test_m = rng.uniform(0.1, 0.9, size=(n_test, 3))

    corr = compute_spearman_correlation_matrix(oof_m, ["m1", "m2", "m3"])
    assert abs(corr["m1"]["m1"] - 1.0) < 1e-9

    ens_res = evaluate_gbdt_ensembles(oof_m, test_m, y, splits)
    assert ens_res["best_oof_auc"] > 0.7
    assert ens_res["best_test_preds"].shape == (n_test,)

    lin_res = train_linear_oof_cv(train_df, test_df, splits, seed=42)
    assert lin_res["n_numeric_features"] == 2
    assert lin_res["oof_auc"] > 0.7
    assert lin_res["test_preds"].shape == (n_test,)
