"""Atomic ablation B2: Leak-free out-of-fold k-NN target and distance features."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.experiments.ablation_harness import evaluate_ablation_candidate
from src.validation import CVConfig, get_cv_splits

KNN_METRIC_FEATURES: list[str] = [
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "EXT_SOURCE_MEAN",
    "AGE_YEARS",
    "CREDIT_TO_ANNUITY_RATIO",
    "CREDIT_TO_GOODS_RATIO",
]


def _fit_impute_and_scale(
    x_train: np.ndarray,
    x_query: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Impute NaNs with train-only medians and standardize using train-only StandardScaler."""
    medians = np.nanmedian(x_train, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)

    x_tr_imp = np.where(np.isnan(x_train), medians, x_train)
    x_q_imp = np.where(np.isnan(x_query), medians, x_query)

    scaler = StandardScaler()
    x_tr_scaled = scaler.fit_transform(x_tr_imp)
    x_q_scaled = scaler.transform(x_q_imp)
    return x_tr_scaled, x_q_scaled


def _query_knn_stats(
    x_train_scaled: np.ndarray,
    y_train: np.ndarray,
    x_query_scaled: np.ndarray,
    ks: tuple[int, ...],
) -> dict[str, np.ndarray]:
    """Fit NearestNeighbors on train features and compute target/distance means for each k."""
    max_k = max(ks)
    if x_train_scaled.shape[0] < max_k:
        raise ValueError(
            f"Training fold has {x_train_scaled.shape[0]} rows, fewer than max(ks)={max_k}."
        )

    nn = NearestNeighbors(n_neighbors=max_k, metric="euclidean", n_jobs=4)
    nn.fit(x_train_scaled)
    distances, indices = nn.kneighbors(x_query_scaled, n_neighbors=max_k, return_distance=True)

    neighbor_targets = y_train[indices]
    results: dict[str, np.ndarray] = {}
    for k in ks:
        results[f"KNN_TARGET_MEAN_K{k}"] = neighbor_targets[:, :k].mean(axis=1)
        results[f"KNN_DIST_MEAN_K{k}"] = distances[:, :k].mean(axis=1)
    return results


def compute_b2_features(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    ks: tuple[int, ...] = (30, 100, 500),
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """Compute leak-free OOF and full-train test k-NN target and distance features."""
    if not ks:
        raise ValueError("ks must contain at least one positive integer.")
    if any(k <= 0 for k in ks):
        raise ValueError(f"All k values must be positive, got {ks}.")

    missing_train = [c for c in KNN_METRIC_FEATURES if c not in train_df.columns]
    if missing_train:
        raise ValueError(f"train_df missing required metric columns: {missing_train}")
    missing_test = [c for c in KNN_METRIC_FEATURES if c not in test_df.columns]
    if missing_test:
        raise ValueError(f"test_df missing required metric columns: {missing_test}")
    if "TARGET" not in train_df.columns:
        raise ValueError("train_df missing required 'TARGET' column.")

    added_cols: list[str] = []
    for k in ks:
        added_cols.append(f"KNN_TARGET_MEAN_K{k}")
        added_cols.append(f"KNN_DIST_MEAN_K{k}")

    x_train_all = train_df.select(KNN_METRIC_FEATURES).to_numpy().astype(np.float64)
    y_train_all = train_df["TARGET"].to_numpy().astype(np.float64)
    x_test_all = test_df.select(KNN_METRIC_FEATURES).to_numpy().astype(np.float64)

    oof_arrays: dict[str, np.ndarray] = {
        col: np.zeros(train_df.height, dtype=np.float64) for col in added_cols
    }

    cv_config = CVConfig(strategy="stratified_kfold", n_splits=n_splits, random_state=random_state)
    splits = get_cv_splits(train_df, target_col="TARGET", config=cv_config)

    for tr_idx, val_idx in splits:
        x_tr_scaled, x_val_scaled = _fit_impute_and_scale(
            x_train=x_train_all[tr_idx],
            x_query=x_train_all[val_idx],
        )
        fold_stats = _query_knn_stats(
            x_train_scaled=x_tr_scaled,
            y_train=y_train_all[tr_idx],
            x_query_scaled=x_val_scaled,
            ks=ks,
        )
        for col, values in fold_stats.items():
            oof_arrays[col][val_idx] = values

    x_full_tr_scaled, x_test_scaled = _fit_impute_and_scale(
        x_train=x_train_all,
        x_query=x_test_all,
    )
    test_stats = _query_knn_stats(
        x_train_scaled=x_full_tr_scaled,
        y_train=y_train_all,
        x_query_scaled=x_test_scaled,
        ks=ks,
    )

    train_out = train_df.with_columns(
        [pl.Series(name=col, values=oof_arrays[col], dtype=pl.Float64) for col in added_cols]
    )
    test_out = test_df.with_columns(
        [pl.Series(name=col, values=test_stats[col], dtype=pl.Float64) for col in added_cols]
    )
    return train_out, test_out, added_cols


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the B2 k-NN OOF ablation experiment."""
    parser = argparse.ArgumentParser(description="Run Atomic Ablation B2 (k-NN OOF features).")
    parser.add_argument(
        "--run-name",
        type=str,
        default="exp_b2_knn_oof",
        help="MLflow run name for the ablation experiment.",
    )
    return parser.parse_args()


def main() -> None:
    """Load processed data, compute B2 k-NN features, and run ablation evaluation."""
    args = parse_args()
    train_path = Path("data/processed/train_fe.parquet")
    test_path = Path("data/processed/test_fe.parquet")

    train_df = pl.read_parquet(train_path)
    test_df = pl.read_parquet(test_path)

    t0 = time.perf_counter()
    train_out, _, added_cols = compute_b2_features(train_df=train_df, test_df=test_df)
    fe_elapsed = time.perf_counter() - t0
    print(f"Computed B2 k-NN features ({len(added_cols)} cols) in {fe_elapsed:.2f}s")

    report = evaluate_ablation_candidate(
        experiment_id="B2_knn_oof",
        train_candidate=train_out,
        added_features=added_cols,
        run_name=args.run_name,
        output_json_path="reports/ablations/b2_knn_oof.json",
    )
    print(
        f"B2_knn_oof finished: oof_roc_auc={report['oof_roc_auc']:.6f}, "
        f"delta_oof_auc={report['delta_oof_auc']:+.6f}, verdict={report['verdict']}"
    )


if __name__ == "__main__":
    main()
