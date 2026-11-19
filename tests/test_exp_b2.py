"""Tests for Atomic Ablation B2 (leak-free OOF k-NN features)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.exp_b2_knn_oof import KNN_METRIC_FEATURES, compute_b2_features
from src.validation import CVConfig, get_cv_splits


def _make_synthetic_df(n_rows: int = 30, include_nulls: bool = False) -> pl.DataFrame:
    """Create a deterministic synthetic Polars DataFrame with the 7 k-NN metric features."""
    data: dict[str, list[float | int | None]] = {
        "SK_ID_CURR": list(range(1000, 1000 + n_rows)),
        "TARGET": [i % 2 for i in range(n_rows)],
    }
    for col_idx, col in enumerate(KNN_METRIC_FEATURES):
        values: list[float | None] = [float(i * (col_idx + 1)) for i in range(n_rows)]
        if include_nulls and col_idx == 0:
            values[0] = None
            values[-1] = None
        data[col] = values
    return pl.DataFrame(data)


def test_compute_b2_features_no_self_leakage_and_bounds() -> None:
    """Verify OOF k-NN features have no self-leakage, stay in [0, 1], and handle nulls."""
    train_df = _make_synthetic_df(n_rows=30, include_nulls=True)
    test_df = _make_synthetic_df(n_rows=10, include_nulls=True).drop("TARGET")

    train_out, test_out, added_cols = compute_b2_features(
        train_df=train_df,
        test_df=test_df,
        ks=(3, 5),
        n_splits=5,
        random_state=42,
    )

    expected_cols = [
        "KNN_TARGET_MEAN_K3",
        "KNN_DIST_MEAN_K3",
        "KNN_TARGET_MEAN_K5",
        "KNN_DIST_MEAN_K5",
    ]
    assert added_cols == expected_cols
    assert all(col in train_out.columns for col in added_cols)
    assert all(col in test_out.columns for col in added_cols)
    assert train_out.height == train_df.height
    assert test_out.height == test_df.height

    for k in (3, 5):
        target_col = f"KNN_TARGET_MEAN_K{k}"
        dist_col = f"KNN_DIST_MEAN_K{k}"

        for df_out in (train_out, test_out):
            assert df_out[target_col].null_count() == 0
            assert df_out[dist_col].null_count() == 0
            target_vals = df_out[target_col].to_numpy()
            dist_vals = df_out[dist_col].to_numpy()
            assert np.all(np.isfinite(target_vals))
            assert np.all((target_vals >= 0.0) & (target_vals <= 1.0))
            assert np.all(np.isfinite(dist_vals))
            assert np.all(dist_vals >= 0.0)

    # Distance mean must be monotonically non-decreasing with k
    assert np.all(
        train_out["KNN_DIST_MEAN_K5"].to_numpy() >= train_out["KNN_DIST_MEAN_K3"].to_numpy() - 1e-12
    )
    assert np.all(
        test_out["KNN_DIST_MEAN_K5"].to_numpy() >= test_out["KNN_DIST_MEAN_K3"].to_numpy() - 1e-12
    )


def test_compute_b2_oof_excludes_val_idx_neighbors() -> None:
    """Verify OOF neighbors never come from val_idx (strictly positive distance for distinct rows)."""
    # All rows have strictly distinct feature vectors without nulls
    train_df = _make_synthetic_df(n_rows=30, include_nulls=False)
    test_df = _make_synthetic_df(n_rows=8, include_nulls=False).drop("TARGET")

    train_out, _, _ = compute_b2_features(
        train_df=train_df,
        test_df=test_df,
        ks=(3, 5),
        n_splits=5,
        random_state=42,
    )

    # If a validation row matched itself (distance 0), K3 mean distance would be strictly smaller
    # than the minimum possible mean distance to 3 distinct train_idx points.
    splits = get_cv_splits(
        train_df,
        target_col="TARGET",
        config=CVConfig(strategy="stratified_kfold", n_splits=5, random_state=42),
    )
    dist_k3 = train_out["KNN_DIST_MEAN_K3"].to_numpy()
    assert np.all(dist_k3 > 0.0)

    # Check fold-by-fold: for each val_idx, target mean matches only train_idx targets
    # (specifically, if val_idx were included as its own nearest neighbor, dist_k3 would drop).
    x_raw = train_df.select(KNN_METRIC_FEATURES).to_numpy().astype(np.float64)
    for tr_idx, val_idx in splits:
        tr_std = np.std(x_raw[tr_idx], axis=0)
        # Minimum step between distinct integer-indexed rows in standardized space
        min_step = float(np.sqrt(np.sum((1.0 / tr_std) ** 2)))
        # Closest 3 distinct neighbors in train_idx must have distances >= [1, 1, 2]*step or [1, 2, 3]*step
        # Mean of 3 non-zero distances >= (1 + 1 + 2)/3 * step = (4/3) * step > (2/3) * step (if 0 included)
        assert np.all(dist_k3[val_idx] >= (4.0 / 3.0) * min_step - 1e-9)


def test_b2_report_json_valid() -> None:
    """Verify reports/ablations/b2_knn_oof.json exists and contains valid ablation metrics."""
    report_path = Path("reports/ablations/b2_knn_oof.json")
    assert report_path.is_file(), f"Missing ablation report: {report_path}"
    assert report_path.stat().st_size > 0

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["experiment_id"] == "B2_knn_oof"
    assert payload["verdict"] in {"PROMOTED", "REJECTED"}
    assert 0.0 < float(payload["oof_roc_auc"]) < 1.0
    assert isinstance(payload["delta_oof_auc"], float)
    assert len(payload["added_features"]) == 6
    assert "added_features_gain_ranking" in payload
