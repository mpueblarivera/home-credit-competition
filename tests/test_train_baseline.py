"""Unit and integration tests for src/train_baseline.py and baseline modeling deliverables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train_baseline import (
    TUTORIAL_5_FEATURES,
    get_baseline_lgbm_params,
    parse_args,
    validate_submission_against_sample,
)
from src.utils.mlflow_tracking import compute_file_sha256


def test_parse_args_defaults() -> None:
    """Verify CLI parser defaults match specification."""
    args = parse_args([])
    assert args.run_name == "baseline_lgbm_v1"
    assert args.cv_strategy == "stratified_kfold"
    assert args.n_splits == 5
    assert args.seed == 42


def test_get_baseline_lgbm_params() -> None:
    """Verify baseline LightGBM hyperparameters match required configuration."""
    params = get_baseline_lgbm_params(seed=42, fold=3)
    assert params["n_estimators"] == 3000
    assert params["learning_rate"] == 0.03
    assert params["num_leaves"] == 31
    assert params["max_depth"] == -1
    assert params["subsample_for_bin"] == 50000
    assert params["colsample_bytree"] == 0.75
    assert params["subsample"] == 0.8
    assert params["subsample_freq"] == 1
    assert params["reg_alpha"] == 1.0
    assert params["reg_lambda"] == 2.0
    assert params["min_child_samples"] == 50
    assert params["random_state"] == 45
    assert params["n_jobs"] == 4
    assert params["importance_type"] == "gain"
    assert params["verbose"] == -1
    assert len(TUTORIAL_5_FEATURES) == 5


def test_submission_csv_contract_and_alignment() -> None:
    """Verify output/submission.csv has shape (61500, 2), exact IDs, 0 nulls/NaNs, and probabilities in (0.0, 1.0)."""
    sub_path = PROJECT_ROOT / "output" / "submission.csv"
    sample_csv_path = PROJECT_ROOT / "input" / "sample_submission.csv"
    sample_pq_path = PROJECT_ROOT / "data" / "raw" / "sample_submission.parquet"

    assert sub_path.is_file() and sub_path.stat().st_size > 0
    assert sample_csv_path.is_file()

    sub_df = pl.read_csv(sub_path)
    sample_df = pl.read_csv(sample_csv_path)

    assert sub_df.shape == (61500, 2)
    assert sub_df.columns == ["SK_ID_CURR", "TARGET"]
    assert np.array_equal(
        sub_df["SK_ID_CURR"].to_numpy(),
        sample_df["SK_ID_CURR"].to_numpy(),
    )

    assert int(sub_df["SK_ID_CURR"].null_count()) == 0
    assert int(sub_df["TARGET"].null_count()) == 0
    assert int(sub_df["TARGET"].is_nan().sum()) == 0

    preds = sub_df["TARGET"].to_numpy()
    assert np.all((preds > 0.0) & (preds < 1.0))

    val_meta = validate_submission_against_sample(
        submission_path=sub_path,
        sample_submission_parquet_path=sample_pq_path,
        expected_rows=61500,
    )
    assert val_meta["rows"] == 61500
    assert val_meta["null_count"] == 0
    assert val_meta["nan_count"] == 0
    assert 0.0 < val_meta["min_prob"] < val_meta["max_prob"] < 1.0


def test_oof_predictions_csv_contract() -> None:
    """Verify output/oof_predictions.csv has 171,202 rows, required columns, and 0 nulls."""
    oof_path = PROJECT_ROOT / "output" / "oof_predictions.csv"
    train_pq_path = PROJECT_ROOT / "data" / "processed" / "train_fe.parquet"

    assert oof_path.is_file() and oof_path.stat().st_size > 0
    oof_df = pl.read_csv(oof_path)
    train_df = pl.read_parquet(train_pq_path, columns=["SK_ID_CURR", "TARGET"])

    assert oof_df.height == 171202
    assert oof_df.columns == ["SK_ID_CURR", "fold", "TARGET", "oof_prediction"]

    for col in oof_df.columns:
        assert int(oof_df[col].null_count()) == 0, f"Column {col} has nulls"

    assert int(oof_df["oof_prediction"].is_nan().sum()) == 0
    assert np.array_equal(
        oof_df["SK_ID_CURR"].to_numpy(),
        train_df["SK_ID_CURR"].to_numpy(),
    )
    assert np.array_equal(
        oof_df["TARGET"].to_numpy(),
        train_df["TARGET"].to_numpy(),
    )
    assert set(oof_df["fold"].unique().to_list()) == {0, 1, 2, 3, 4}

    oof_preds = oof_df["oof_prediction"].to_numpy()
    assert np.all((oof_preds > 0.0) & (oof_preds < 1.0))


def test_baseline_metrics_json_and_summary_report() -> None:
    """Verify reports/baseline_metrics.json includes SHA-256 hashes, oof_roc_auc >= 0.745, and beats tutorial."""
    metrics_path = PROJECT_ROOT / "reports" / "baseline_metrics.json"
    summary_path = PROJECT_ROOT / "reports" / "baseline_summary.md"
    train_pq_path = PROJECT_ROOT / "data" / "processed" / "train_fe.parquet"
    test_pq_path = PROJECT_ROOT / "data" / "processed" / "test_fe.parquet"

    assert metrics_path.is_file() and metrics_path.stat().st_size > 0
    assert summary_path.is_file() and summary_path.stat().st_size > 0

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    summary_text = summary_path.read_text(encoding="utf-8")

    expected_train_sha = compute_file_sha256(train_pq_path)
    expected_test_sha = compute_file_sha256(test_pq_path)

    assert payload["datasets"]["train_fe_sha256"] == expected_train_sha
    assert payload["datasets"]["test_fe_sha256"] == expected_test_sha
    assert payload["datasets"]["train_fe"]["train_fe_sha256"] == expected_train_sha
    assert payload["datasets"]["test_fe"]["test_fe_sha256"] == expected_test_sha

    assert expected_train_sha in summary_text
    assert expected_test_sha in summary_text

    oof_auc = float(payload["oof_roc_auc"])
    tut_auc = float(payload["tutorial_5feat_oof_auc"])
    lift = float(payload["auc_lift_vs_tutorial"])

    assert oof_auc >= 0.745, f"Expected oof_roc_auc >= 0.745, got {oof_auc}"
    assert oof_auc > tut_auc, f"Expected oof_roc_auc ({oof_auc}) > tutorial_5feat_oof_auc ({tut_auc})"
    assert lift > 0.0

    for slice_col in (
        "EXT_SOURCE_MISSING_COUNT",
        "DAYS_EMPLOYED_ANOM",
        "NAME_INCOME_TYPE",
        "NAME_EDUCATION_TYPE",
    ):
        assert slice_col in payload["slice_diagnostics"]
        assert len(payload["slice_diagnostics"][slice_col]) > 0


def test_no_loose_png_files_in_repository() -> None:
    """Verify no loose .png files exist in the repository outside MLflow storage."""
    loose_pngs: list[Path] = list(PROJECT_ROOT.glob("*.png"))
    for path in PROJECT_ROOT.glob("*/*.png"):
        if path.parts[-2] not in {"mlruns", "mlartifacts", ".venv"}:
            loose_pngs.append(path)
    assert loose_pngs == [], f"Found unexpected loose PNG files: {loose_pngs}"
