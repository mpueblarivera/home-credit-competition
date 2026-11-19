"""Unit and artifact validation tests for src/experiments/exp_b1_ext_imputation.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.exp_b1_ext_imputation import (
    TARGET_EXT_COLS,
    compute_b1_features,
    select_b1_predictors,
)


def _make_synthetic_b1_datasets(
    n_train: int = 200,
    n_test: int = 60,
    seed: int = 42,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Create deterministic synthetic train/test Polars DataFrames with missing EXT_SOURCE_1/3."""
    rng = np.random.default_rng(seed)

    def _build_frame(n_rows: int, id_offset: int, include_target: bool) -> pl.DataFrame:
        age_years = rng.uniform(20.0, 65.0, size=n_rows)
        income = rng.lognormal(mean=11.5, sigma=0.5, size=n_rows)
        contract_type = rng.choice(["Cash loans", "Revolving loans"], size=n_rows)

        ext1_raw = np.clip(0.3 + 0.005 * age_years + rng.normal(0.0, 0.08, size=n_rows), 0.01, 0.99)
        ext2_raw = np.clip(0.5 + rng.normal(0.0, 0.15, size=n_rows), 0.01, 0.99)
        ext3_raw = np.clip(0.4 + 0.004 * age_years + rng.normal(0.0, 0.10, size=n_rows), 0.01, 0.99)

        ext1_mask = rng.uniform(0.0, 1.0, size=n_rows) < 0.35
        ext3_mask = rng.uniform(0.0, 1.0, size=n_rows) < 0.25
        ext1 = np.where(ext1_mask, np.nan, ext1_raw)
        ext3 = np.where(ext3_mask, np.nan, ext3_raw)

        data: dict[str, object] = {
            "SK_ID_CURR": np.arange(id_offset, id_offset + n_rows, dtype=np.int64),
            "AGE_YEARS": age_years,
            "AMT_INCOME_TOTAL": income,
            "NAME_CONTRACT_TYPE": contract_type,
            "EXT_SOURCE_1": ext1,
            "EXT_SOURCE_2": ext2_raw,
            "EXT_SOURCE_3": ext3,
            "EXT_SOURCE_MEAN": np.nanmean(np.vstack([ext1, ext2_raw, ext3]), axis=0),
            "EXT_MEAN_x_AGE": age_years * 0.5,
            "OOF_TE_CONTRACT": rng.uniform(0.05, 0.15, size=n_rows),
            "ORGANIZATION_TYPE_OOF_TE": rng.uniform(0.05, 0.15, size=n_rows),
        }
        if include_target:
            logits = -2.0 + 0.02 * (40.0 - age_years) + rng.normal(0.0, 0.5, size=n_rows)
            probs = 1.0 / (1.0 + np.exp(-logits))
            data["TARGET"] = (rng.uniform(0.0, 1.0, size=n_rows) < probs).astype(np.int32)

        df = pl.DataFrame(data)
        return df.with_columns(
            [
                pl.col("EXT_SOURCE_1").fill_nan(None),
                pl.col("EXT_SOURCE_3").fill_nan(None),
            ]
        )

    return _build_frame(n_train, 100000, True), _build_frame(n_test, 200000, False)


def test_select_b1_predictors_excludes_leakage_columns() -> None:
    """Verify predictor selection excludes EXT_SOURCE_*, EXT_MEAN*, TARGET, SK_ID_CURR, and OOF_TE*."""
    train_df, test_df = _make_synthetic_b1_datasets(n_train=60, n_test=20, seed=7)
    predictors = select_b1_predictors(train_df=train_df, test_df=test_df)

    assert set(predictors) == {"AGE_YEARS", "AMT_INCOME_TOTAL", "NAME_CONTRACT_TYPE"}
    for col in predictors:
        assert "EXT_SOURCE" not in col
        assert "EXT_MEAN" not in col
        assert "OOF_TE" not in col
        assert "TARGET" not in col
        assert "SK_ID_CURR" not in col


def test_compute_b1_features_no_nulls_in_imputed_and_valid_residuals() -> None:
    """Verify OOF imputation produces bounded predictions, null-free imputed cols, and exact residuals."""
    train_df, test_df = _make_synthetic_b1_datasets(n_train=200, n_test=60, seed=42)
    train_out, test_out, added_cols = compute_b1_features(
        train_df=train_df,
        test_df=test_df,
        n_splits=5,
        random_state=42,
    )

    expected_cols = [
        "EXT_SOURCE_1_OOF_HAT",
        "EXT_SOURCE_1_IMPUTED",
        "EXT_SOURCE_1_RESIDUAL",
        "EXT_SOURCE_3_OOF_HAT",
        "EXT_SOURCE_3_IMPUTED",
        "EXT_SOURCE_3_RESIDUAL",
        "EXT_SOURCE_IMPUTED_MEAN",
    ]
    assert added_cols == expected_cols

    for frame in (train_out, test_out):
        for col in expected_cols:
            assert col in frame.columns

        for ext_col in TARGET_EXT_COLS:
            hat_col = f"{ext_col}_OOF_HAT"
            imp_col = f"{ext_col}_IMPUTED"
            res_col = f"{ext_col}_RESIDUAL"

            assert frame[hat_col].null_count() == 0
            assert frame[imp_col].null_count() == 0

            hat_vals = frame[hat_col].to_numpy()
            assert np.all((hat_vals >= 0.0) & (hat_vals <= 1.0))

            is_null = frame[ext_col].is_null()
            assert frame.filter(is_null)[res_col].null_count() == frame.filter(is_null).height
            assert frame.filter(~is_null)[res_col].null_count() == 0

            non_null_df = frame.filter(~is_null)
            np.testing.assert_allclose(
                non_null_df[imp_col].to_numpy(),
                non_null_df[ext_col].to_numpy(),
                rtol=1e-6,
                atol=1e-6,
            )
            np.testing.assert_allclose(
                non_null_df[res_col].to_numpy(),
                non_null_df[ext_col].to_numpy() - non_null_df[hat_col].to_numpy(),
                rtol=1e-6,
                atol=1e-6,
            )

        assert frame["EXT_SOURCE_IMPUTED_MEAN"].null_count() == 0


def test_b1_ablation_report_json_is_valid() -> None:
    """Verify reports/ablations/b1_ext_imputation.json exists and conforms to the ablation schema."""
    report_path = PROJECT_ROOT / "reports" / "ablations" / "b1_ext_imputation.json"
    assert report_path.is_file(), f"Missing B1 report JSON at {report_path}"

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["experiment_id"] == "B1_ext_imputation"
    assert payload["added_feature_count"] == 7
    assert isinstance(payload["oof_roc_auc"], float)
    assert isinstance(payload["delta_oof_auc"], float)
    assert payload["verdict"] in {"PROMOTED", "REJECTED"}
    assert len(payload["fold_roc_aucs"]) == 5
    assert "oof_preds" not in payload
