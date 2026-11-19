"""Tests for Phase 5 v3 expert meta-stacking, isolated MLP gate, and submission contract."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.ensemble_v3 import (
    ML02_BENCHMARK_OOF_ROC_AUC,
    ML03_BENCHMARK_OOF_ROC_AUC,
    MLP_PROMOTION_MARGIN,
    compute_regime_slice_aucs,
    compute_spearman_correlation_matrix,
    evaluate_m1_ensembles,
    evaluate_m2_with_mlp,
    get_model_specs,
    parse_args,
)
from src.train_baseline import validate_submission_against_sample
from src.validation import CVConfig, get_cv_splits

SUBMISSION_PATH = Path("output/submission.csv")
SAMPLE_SUBMISSION_PATH = Path("data/raw/sample_submission.parquet")
METRICS_V3_PATH = Path("reports/ensemble_v3_metrics.json")
SUMMARY_V3_PATH = Path("reports/ensemble_v3_summary.md")


def test_submission_contract_v3() -> None:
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


def test_ensemble_v3_metrics_comparison_and_gate() -> None:
    """Verify explicit M0 vs M1 vs M2 comparison, MLP gate, and submission_updated flag."""
    assert METRICS_V3_PATH.is_file(), f"Missing metrics JSON: {METRICS_V3_PATH}"
    payload = json.loads(METRICS_V3_PATH.read_text(encoding="utf-8"))

    comp = payload["progressive_comparison"]
    assert "M0_ml02_benchmark" in comp
    assert "M1_gbdt_plus_experts" in comp
    assert "M2_plus_mlp_isolated" in comp

    m0 = comp["M0_ml02_benchmark"]
    m1 = comp["M1_gbdt_plus_experts"]
    m2 = comp["M2_plus_mlp_isolated"]

    assert 0.5 < m0["oof_auc"] < 1.0
    assert 0.5 < m1["base_experts_oof_auc"] < 1.0
    assert 0.5 < m2["mlp_stack_oof_auc"] < 1.0

    for strategy_name in ("weighted_rank_avg", "logit_stacking", "conditional_regime_blending"):
        assert strategy_name in m1["strategies"]
        assert 0.5 < m1["strategies"][strategy_name]["oof_auc"] < 1.0

    expected_mlp_promoted = m2["mlp_stack_oof_auc"] > (
        m1["base_experts_oof_auc"] + MLP_PROMOTION_MARGIN
    )
    assert m2["mlp_promoted"] is expected_mlp_promoted
    assert payload["champion_decision"]["mlp_promoted"] is expected_mlp_promoted

    if expected_mlp_promoted:
        assert m2["status"] == "promoted"
        assert payload["champion_decision"]["champion_stage"] == "M2"
        assert payload["final_oof_roc_auc"] == m2["mlp_stack_oof_auc"]
    else:
        assert m2["status"] == "discarded_non_official"
        assert payload["champion_decision"]["champion_stage"] == "M1"
        assert payload["final_oof_roc_auc"] == m1["base_experts_oof_auc"]

    expected_benchmark = (
        ML03_BENCHMARK_OOF_ROC_AUC if payload.get("use_v3_gbdt") else ML02_BENCHMARK_OOF_ROC_AUC
    )
    expected_updated = payload["final_oof_roc_auc"] > expected_benchmark
    assert payload["submission_updated"] is expected_updated


def test_get_model_specs_and_cli_flag() -> None:
    """Verify --use-v3-gbdt flag switches GBDT OOF/test specs from optuna to v3."""
    optuna_specs = get_model_specs(use_v3_gbdt=False)
    v3_specs = get_model_specs(use_v3_gbdt=True)

    assert optuna_specs[0][1] == "oof_lgbm_optuna.parquet"
    assert optuna_specs[1][1] == "oof_catboost_optuna.parquet"
    assert optuna_specs[2][1] == "oof_xgb_optuna.parquet"

    assert v3_specs[0][1] == "oof_lgbm_v3.parquet"
    assert v3_specs[0][2] == "test_lgbm_v3.parquet"
    assert v3_specs[1][1] == "oof_catboost_v3.parquet"
    assert v3_specs[1][2] == "test_catboost_v3.parquet"
    assert v3_specs[2][1] == "oof_xgb_v3.parquet"
    assert v3_specs[2][2] == "test_xgb_v3.parquet"
    assert v3_specs[3:] == optuna_specs[3:]

    default_args = parse_args([])
    assert default_args.use_v3_gbdt is False
    v3_args = parse_args(["--run-name", "ensemble_v3_final", "--use-v3-gbdt"])
    assert v3_args.use_v3_gbdt is True
    assert v3_args.run_name == "ensemble_v3_final"


def test_ensemble_v3_summary_and_no_loose_pngs() -> None:
    """Verify ensemble_v3_summary.md exists and zero loose PNGs exist."""
    assert SUMMARY_V3_PATH.is_file() and SUMMARY_V3_PATH.stat().st_size > 0
    root = Path(".")
    loose_pngs = [p for p in root.glob("*.png") if p.is_file()] + [
        p for p in root.glob("*/*.png") if p.is_file()
    ]
    assert loose_pngs == [], f"Found loose PNG files: {loose_pngs}"


def test_ensemble_v3_helpers_synthetic() -> None:
    """Unit test M1/M2 OOF meta-stacking and regime-slice helpers on synthetic data."""
    import polars as pl

    rng = np.random.default_rng(42)
    n_train = 180
    n_test = 40
    x1 = rng.normal(size=n_train)
    x2 = rng.normal(size=n_train)
    y = (0.7 * x1 + 0.5 * x2 + rng.normal(scale=0.4, size=n_train) > 0).astype(np.int32)

    train_df = pl.DataFrame({"SK_ID_CURR": np.arange(n_train), "TARGET": y})
    splits = get_cv_splits(
        train_df,
        target_col="TARGET",
        config=CVConfig(strategy="stratified_kfold", n_splits=3, random_state=42),
    )

    def _sig(arr: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-arr))

    oof_7 = np.column_stack(
        [
            _sig(x1 + rng.normal(scale=0.2, size=n_train)),
            _sig(x2 + rng.normal(scale=0.2, size=n_train)),
            _sig(0.5 * x1 + 0.5 * x2 + rng.normal(scale=0.2, size=n_train)),
            _sig(0.4 * x1 + rng.normal(scale=0.3, size=n_train)),
            _sig(0.6 * x1 + 0.2 * x2 + rng.normal(scale=0.25, size=n_train)),
            _sig(0.2 * x1 + 0.6 * x2 + rng.normal(scale=0.25, size=n_train)),
            _sig(0.3 * x1 + 0.3 * x2 + rng.normal(scale=0.4, size=n_train)),
        ]
    )
    test_7 = rng.uniform(0.1, 0.9, size=(n_test, 7))

    names = ["lgbm", "catboost", "xgb", "no_ext", "regime_employed", "regime_bureau", "mlp"]
    corr = compute_spearman_correlation_matrix(oof_7, names)
    assert abs(corr["lgbm"]["lgbm"] - 1.0) < 1e-9

    train_emp_anom = rng.random(n_train) < 0.25
    train_ext_miss = rng.random(n_train) < 0.30
    test_emp_anom = rng.random(n_test) < 0.25
    test_ext_miss = rng.random(n_test) < 0.30

    m1_res = evaluate_m1_ensembles(
        oof_7[:, :6],
        test_7[:, :6],
        y,
        splits,
        train_emp_anom=train_emp_anom,
        train_ext_miss=train_ext_miss,
        test_emp_anom=test_emp_anom,
        test_ext_miss=test_ext_miss,
    )
    assert m1_res["best_oof_auc"] > 0.7
    assert m1_res["best_test_preds"].shape == (n_test,)

    m2_res = evaluate_m2_with_mlp(
        oof_7,
        test_7,
        y,
        splits,
        m1_best_strategy=m1_res["best_strategy"],
        train_emp_anom=train_emp_anom,
        train_ext_miss=train_ext_miss,
        test_emp_anom=test_emp_anom,
        test_ext_miss=test_ext_miss,
    )
    assert m2_res["oof_auc"] > 0.7
    assert m2_res["test_preds"].shape == (n_test,)

    slices = compute_regime_slice_aucs(y, m1_res["best_oof_preds"], train_emp_anom, train_ext_miss)
    assert "global" in slices and slices["global"] == m1_res["best_oof_auc"]
