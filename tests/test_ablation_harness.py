"""Unit and integration tests for src/experiments/ablation_harness.py using Polars and NumPy."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.ablation_harness import (
    DEFAULT_BASELINE_OOF_ROC_AUC,
    DEFAULT_BASELINE_STD_FOLD_ROC_AUC,
    decide_promotion,
    evaluate_ablation_candidate,
    evaluate_slice_lift,
    load_baseline_benchmark,
)


@pytest.mark.parametrize(
    ("delta_oof_auc", "delta_std", "expected_promoted", "expected_verdict"),
    [
        (0.0002, 0.0010, True, "PROMOTED"),
        (0.758533 - 0.758333, 0.0005, True, "PROMOTED"),
        (0.0001, 0.0005, False, "REJECTED"),
        (0.0000, -0.0001, True, "PROMOTED"),
        (0.0000, 0.0000, False, "REJECTED"),
        (0.0000, 0.0002, False, "REJECTED"),
        (-0.0001, -0.0010, False, "REJECTED"),
    ],
)
def test_decide_promotion_boundary_cases(
    delta_oof_auc: float,
    delta_std: float,
    expected_promoted: bool,
    expected_verdict: str,
) -> None:
    """Verify deterministic promotion rule across all boundary cases."""
    promoted, verdict = decide_promotion(delta_oof_auc=delta_oof_auc, delta_std=delta_std)
    assert promoted is expected_promoted
    assert verdict == expected_verdict


def test_load_baseline_benchmark_and_fallback(tmp_path: Path) -> None:
    """Verify baseline metrics loading from JSON and fallback when missing."""
    missing_path = tmp_path / "does_not_exist.json"
    oof_auc, std_auc = load_baseline_benchmark(missing_path)
    assert oof_auc == DEFAULT_BASELINE_OOF_ROC_AUC
    assert std_auc == DEFAULT_BASELINE_STD_FOLD_ROC_AUC

    custom_path = tmp_path / "baseline_metrics.json"
    custom_path.write_text(
        json.dumps({"oof_roc_auc": 0.761234, "std_fold_roc_auc": 0.0025}),
        encoding="utf-8",
    )
    loaded_oof, loaded_std = load_baseline_benchmark(custom_path)
    assert loaded_oof == pytest.approx(0.761234)
    assert loaded_std == pytest.approx(0.0025)


def _make_synthetic_train_df(n_rows: int = 250, seed: int = 42) -> pl.DataFrame:
    """Create a deterministic synthetic Polars DataFrame for end-to-end ablation tests."""
    rng = np.random.default_rng(seed)
    sk_ids = np.arange(100000, 100000 + n_rows, dtype=np.int64)
    f_base_num = rng.normal(0.0, 1.0, size=n_rows)
    f_base_cat = rng.choice(["Working", "Pensioner", "State servant"], size=n_rows)
    f_added_1 = rng.normal(0.0, 1.0, size=n_rows)
    f_added_2 = rng.uniform(0.0, 1.0, size=n_rows)

    logits = 0.9 * f_base_num + 1.1 * f_added_1 - 0.5
    probs = 1.0 / (1.0 + np.exp(-logits))
    target = (rng.uniform(0.0, 1.0, size=n_rows) < probs).astype(np.int32)

    return pl.DataFrame(
        {
            "SK_ID_CURR": sk_ids,
            "TARGET": target,
            "BASE_NUM": f_base_num,
            "NAME_INCOME_TYPE": f_base_cat,
            "ADDED_FEAT_1": f_added_1,
            "ADDED_FEAT_2": f_added_2,
        }
    )


def test_evaluate_ablation_candidate_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify end-to-end ablation execution, JSON report generation, MLflow logging, and slice lift."""
    train_df = _make_synthetic_train_df(n_rows=250, seed=42)
    ref_parquet = tmp_path / "train_fe.parquet"
    train_df.select(["SK_ID_CURR", "TARGET"]).write_parquet(ref_parquet)

    baseline_json = tmp_path / "baseline_metrics.json"
    baseline_oof = 0.650000
    baseline_std = 0.050000
    baseline_json.write_text(
        json.dumps({"oof_roc_auc": baseline_oof, "std_fold_roc_auc": baseline_std}),
        encoding="utf-8",
    )

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)

    output_json = tmp_path / "reports" / "exp_01.json"
    result = evaluate_ablation_candidate(
        experiment_id="EXP-SYNTH-01",
        train_candidate=train_df,
        added_features=["ADDED_FEAT_1", "ADDED_FEAT_2"],
        run_name="ablation_synth_01",
        baseline_metrics_path=baseline_json,
        output_json_path=output_json,
        seed=42,
        n_splits=5,
        reference_train_path=ref_parquet,
    )

    assert len(result["fold_roc_aucs"]) == 5
    assert isinstance(result["oof_preds"], np.ndarray)
    assert result["oof_preds"].shape == (250,)
    assert result["delta_oof_auc"] == pytest.approx(result["oof_roc_auc"] - baseline_oof)
    assert result["delta_std"] == pytest.approx(result["std_fold_roc_auc"] - baseline_std)

    expected_promoted, expected_verdict = decide_promotion(
        result["delta_oof_auc"],
        result["delta_std"],
    )
    assert result["promoted"] is expected_promoted
    assert result["verdict"] == expected_verdict
    assert len(result["added_features_gain_ranking"]) == 2
    assert 0.0 <= result["added_features_gain_share"] <= 100.0

    assert output_json.is_file()
    persisted = json.loads(output_json.read_text(encoding="utf-8"))
    assert "oof_preds" not in persisted
    assert persisted["experiment_id"] == "EXP-SYNTH-01"
    assert persisted["verdict"] == result["verdict"]
    assert persisted["delta_oof_auc"] == pytest.approx(result["delta_oof_auc"])
    assert persisted["delta_std"] == pytest.approx(result["delta_std"])

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    fetched_run = client.get_run(result["mlflow_run_id"])
    assert fetched_run.data.tags["verdict"] == result["verdict"]
    assert "oof_roc_auc" in fetched_run.data.metrics
    assert "delta_oof_auc" in fetched_run.data.metrics
    assert "delta_std" in fetched_run.data.metrics
    assert fetched_run.data.metrics["added_feature_count"] == 2.0
    assert "added_features_gain_share" in fetched_run.data.metrics

    slice_results = evaluate_slice_lift(
        train_df=train_df,
        oof_preds=result["oof_preds"],
        slice_col="NAME_INCOME_TYPE",
        min_count=20,
    )
    assert len(slice_results) > 0
    assert all("roc_auc" in row and row["slice_col"] == "NAME_INCOME_TYPE" for row in slice_results)


def test_evaluate_ablation_candidate_rejects_misaligned_ids(tmp_path: Path) -> None:
    """Verify candidate validation fails when SK_ID_CURR does not match reference parquet."""
    train_df = _make_synthetic_train_df(n_rows=60, seed=7)
    ref_parquet = tmp_path / "train_fe.parquet"
    train_df.with_columns((pl.col("SK_ID_CURR") + 1).alias("SK_ID_CURR")).select(
        ["SK_ID_CURR", "TARGET"]
    ).write_parquet(ref_parquet)

    with pytest.raises(ValueError, match="SK_ID_CURR alignment mismatch"):
        evaluate_ablation_candidate(
            experiment_id="EXP-BAD-ID",
            train_candidate=train_df,
            added_features=["ADDED_FEAT_1"],
            run_name="ablation_bad_id",
            reference_train_path=ref_parquet,
        )
