"""Phase 3 consolidation: apply promoted ablations, run C1 pruning, and persist FE v2 datasets."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import polars as pl
from matplotlib.figure import Figure

from src.experiments.ablation_harness import (
    _get_ablation_lgbm_params,
    evaluate_ablation_candidate,
    load_baseline_benchmark,
)
from src.experiments.exp_a1_org_aggs import compute_a1_features
from src.experiments.exp_a2_ext_div_signals import compute_a2_features
from src.experiments.exp_b1_ext_imputation import compute_b1_features
from src.experiments.exp_b2_knn_oof import compute_b2_features
from src.utils.mlflow_tracking import (
    compute_file_sha256,
    init_mlflow_run,
    log_dataset_version,
    log_figures_as_artifacts,
    write_and_log_artifact,
)
from src.validation import CVConfig, encode_polars_for_lgbm, get_cv_splits

RAW_TRAIN_PATH = Path("data/raw/train.parquet")
BASE_TRAIN_FE_PATH = Path("data/processed/train_fe.parquet")
BASE_TEST_FE_PATH = Path("data/processed/test_fe.parquet")
OUT_TRAIN_FE_V2_PATH = Path("data/processed/train_fe_v2.parquet")
OUT_TEST_FE_V2_PATH = Path("data/processed/test_fe_v2.parquet")
OUT_SUMMARY_PATH = Path("reports/fe_v2_summary.md")

ABLATION_SPECS: tuple[tuple[str, Path, Callable[..., tuple[pl.DataFrame, pl.DataFrame, list[str]]]], ...] = (
    ("A1", Path("reports/ablations/a1_org_aggs.json"), compute_a1_features),
    ("A2", Path("reports/ablations/a2_ext_div_signals.json"), compute_a2_features),
    ("B1", Path("reports/ablations/b1_ext_imputation.json"), compute_b1_features),
    ("B2", Path("reports/ablations/b2_knn_oof.json"), compute_b2_features),
)


def load_ablation_reports(
    specs: tuple[tuple[str, Path, Callable[..., Any]], ...] = ABLATION_SPECS,
) -> dict[str, dict[str, Any]]:
    """Load JSON ablation reports keyed by ablation ID (A1, A2, B1, B2)."""
    reports: dict[str, dict[str, Any]] = {}
    for ablation_id, report_path, _ in specs:
        if not report_path.is_file():
            raise FileNotFoundError(f"Ablation report not found for {ablation_id}: {report_path}")
        reports[ablation_id] = json.loads(report_path.read_text(encoding="utf-8"))
    return reports


def apply_promoted_ablations(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    reports: dict[str, dict[str, Any]],
    specs: tuple[tuple[str, Path, Callable[..., tuple[pl.DataFrame, pl.DataFrame, list[str]]]], ...] = ABLATION_SPECS,
) -> tuple[pl.DataFrame, pl.DataFrame, list[str], list[str]]:
    """Apply only compute_*_features generators whose ablation report has verdict == 'PROMOTED'."""
    train_out = train_df.clone()
    test_out = test_df.clone()
    promoted_ids: list[str] = []
    added_features: list[str] = []

    for ablation_id, _, generator_fn in specs:
        report = reports.get(ablation_id, {})
        if report.get("verdict") == "PROMOTED":
            train_out, test_out, new_cols = generator_fn(train_out, test_out)
            promoted_ids.append(ablation_id)
            added_features.extend(new_cols)

    return train_out, test_out, promoted_ids, added_features


def compute_oof_gain_importances(
    train_df: pl.DataFrame,
    seed: int = 42,
    n_splits: int = 5,
) -> dict[str, float]:
    """Compute 5-fold mean LightGBM gain importance for every predictor column in train_df."""
    excluded = {"SK_ID_CURR", "TARGET"}
    feature_cols = [c for c in train_df.columns if c not in excluded]
    if not feature_cols:
        raise ValueError("No predictor columns found for importance computation.")

    cv_config = CVConfig(strategy="stratified_kfold", n_splits=n_splits, random_state=seed)
    splits = get_cv_splits(train_df, target_col="TARGET", config=cv_config)

    x_train, _, feature_names, categorical_indices = encode_polars_for_lgbm(
        train_df=train_df,
        test_df=None,
        feature_cols=feature_cols,
    )
    y_train = train_df["TARGET"].to_numpy().astype(np.int32)
    gain_importances = np.zeros(len(feature_names), dtype=np.float64)

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        model = lgb.LGBMClassifier(**_get_ablation_lgbm_params(seed=seed, fold_idx=fold_idx))
        fit_kwargs: dict[str, Any] = {
            "eval_set": [(x_train[val_idx], y_train[val_idx])],
            "eval_metric": "auc",
            "callbacks": [lgb.early_stopping(100, verbose=False)],
            "feature_name": feature_names,
        }
        if categorical_indices:
            fit_kwargs["categorical_feature"] = categorical_indices

        model.fit(x_train[tr_idx], y_train[tr_idx], **fit_kwargs)
        gain_importances += model.booster_.feature_importance(importance_type="gain") / n_splits

    return {
        name: float(gain)
        for name, gain in zip(feature_names, gain_importances, strict=True)
    }


def select_features_to_prune(
    feature_cols: list[str],
    gain_importances: dict[str, float],
    original_cols: set[str],
    strategy: str = "zero_gain",
    bottom_pct: float = 0.10,
) -> list[str]:
    """Select columns to prune under a conservative OOF gain-based threshold."""
    if strategy == "zero_gain":
        return [c for c in feature_cols if gain_importances.get(c, 0.0) <= 0.0]

    if strategy == "bottom_pct_non_original":
        non_original = [c for c in feature_cols if c not in original_cols]
        if not non_original:
            return []
        zero_gain_cols = {c for c in feature_cols if gain_importances.get(c, 0.0) <= 0.0}
        n_bottom = int(np.floor(len(non_original) * bottom_pct))
        sorted_non_orig = sorted(non_original, key=lambda c: gain_importances.get(c, 0.0))
        bottom_cols = set(sorted_non_orig[:n_bottom]) if n_bottom > 0 else set()
        drop_set = zero_gain_cols | bottom_cols
        return [c for c in feature_cols if c in drop_set]

    raise ValueError(f"Unsupported pruning strategy: '{strategy}'")


def should_adopt_pruned(
    unpruned_auc: float,
    unpruned_std: float,
    pruned_auc: float,
    pruned_std: float,
    tol: float = 1e-12,
) -> bool:
    """Adopt pruned dataset if OOF AUC improves, or matches unpruned with lower fold std."""
    if pruned_auc > unpruned_auc + tol:
        return True
    return bool(pruned_auc >= unpruned_auc - tol and pruned_std < unpruned_std - tol)


def build_ablation_waterfall_figure(
    baseline_auc: float,
    ablation_rows: list[dict[str, Any]],
) -> Figure:
    """Create a comparative OOF ROC-AUC chart across baseline, A1-B2, and C1 consolidation."""
    labels = ["Baseline"] + [row["label"] for row in ablation_rows]
    aucs = [baseline_auc] + [float(row["oof_roc_auc"]) for row in ablation_rows]
    verdicts = ["BASELINE"] + [str(row["verdict"]) for row in ablation_rows]

    color_map = {
        "BASELINE": "#64748b",
        "PROMOTED": "#16a34a",
        "ADOPTED": "#16a34a",
        "REJECTED": "#dc2626",
        "CONSERVED": "#2563eb",
    }
    colors = [color_map.get(v, "#475569") for v in verdicts]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    bars = ax.bar(labels, aucs, color=colors, edgecolor="#1e293b", linewidth=0.8)
    ax.axhline(baseline_auc, color="#475569", linestyle="--", linewidth=1.2, label="Baseline OOF AUC")

    min_auc = min(aucs)
    max_auc = max(aucs)
    pad = max((max_auc - min_auc) * 0.25, 0.0005)
    ax.set_ylim(min_auc - pad, max_auc + pad)

    for bar, auc, verdict in zip(bars, aucs, verdicts, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + pad * 0.06,
            f"{auc:.6f}\n({verdict})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_title("Atomic Ablation & C1 Consolidation OOF ROC-AUC Comparison", fontsize=12, fontweight="bold")
    ax.set_ylabel("5-Fold OOF ROC-AUC")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def format_fe_v2_summary(
    baseline_auc: float,
    baseline_std: float,
    reports: dict[str, dict[str, Any]],
    promoted_ids: list[str],
    unpruned_result: dict[str, Any],
    c1_trials: list[dict[str, Any]],
    c1_adopted: bool,
    final_result: dict[str, Any],
    train_meta: dict[str, str | int],
    test_meta: dict[str, str | int],
) -> str:
    """Render the Markdown summary report for Phase 3 FE v2 consolidation."""
    c1_verdict = "PROMOTED (ADOPTED)" if c1_adopted else "REJECTED (CONSERVED UNPRUNED)"
    c1_best = max(c1_trials, key=lambda t: (t["oof_roc_auc"], -t["std_fold_roc_auc"])) if c1_trials else None

    lines: list[str] = [
        "# Feature Engineering v2 Consolidation Summary",
        "",
        "## 1. Consolidated Outcome",
        "",
        f"- **Promoted Ablations Applied**: `{', '.join(promoted_ids) if promoted_ids else 'None'}`",
        f"- **Baseline OOF ROC-AUC**: `{baseline_auc:.6f}` (std `{baseline_std:.6f}`)",
        f"- **Unpruned FE v2 OOF ROC-AUC**: `{unpruned_result['oof_roc_auc']:.6f}` (std `{unpruned_result['std_fold_roc_auc']:.6f}`)",
        (
            f"- **Final Consolidated OOF ROC-AUC**: `{final_result['oof_roc_auc']:.6f}` "
            f"(std `{final_result['std_fold_roc_auc']:.6f}`, delta vs baseline `{final_result['oof_roc_auc'] - baseline_auc:+.6f}`)"
        ),
        f"- **C1 Pruning Verdict**: `{c1_verdict}`",
        "",
        "## 2. Atomic Ablation Results (A1, A2, B1, B2, C1)",
        "",
        "| Test | Description | OOF ROC-AUC | Delta vs Baseline | Fold Std | Features Delta | Verdict |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]

    descriptions = {
        "A1": "Organization & Contract-Income Group Aggregations",
        "A2": "External Source Divergences, Payment & Regional Signals",
        "B1": "Leakage-Free OOF Imputation of EXT_SOURCE_1 & EXT_SOURCE_3",
        "B2": "Leakage-Free OOF k-NN Target & Distance Features",
    }
    for ablation_id in ("A1", "A2", "B1", "B2"):
        rep = reports[ablation_id]
        lines.append(
            f"| {ablation_id} | {descriptions[ablation_id]} | "
            f"{rep['oof_roc_auc']:.6f} | {rep['delta_oof_auc']:+.6f} | "
            f"{rep['std_fold_roc_auc']:.6f} | +{rep['added_feature_count']} | {rep['verdict']} |"
        )

    if c1_best is not None:
        c1_delta_base = float(c1_best["oof_roc_auc"]) - baseline_auc
        lines.append(
            f"| C1 | Feature Pruning ({c1_best['strategy']}) | "
            f"{c1_best['oof_roc_auc']:.6f} | {c1_delta_base:+.6f} | "
            f"{c1_best['std_fold_roc_auc']:.6f} | -{c1_best['dropped_count']} | {c1_verdict} |"
        )
    else:
        lines.append(
            f"| C1 | Feature Pruning (no zero-gain/noise candidates) | "
            f"{unpruned_result['oof_roc_auc']:.6f} | {unpruned_result['oof_roc_auc'] - baseline_auc:+.6f} | "
            f"{unpruned_result['std_fold_roc_auc']:.6f} | 0 | {c1_verdict} |"
        )

    lines.extend(
        [
            "",
            "## 3. C1 Feature Pruning Trials",
            "",
            "| Strategy | Dropped Columns | Remaining Predictors | OOF ROC-AUC | Delta vs Unpruned | Fold Std | Adopted |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for trial in c1_trials:
        delta_unpruned = float(trial["oof_roc_auc"]) - float(unpruned_result["oof_roc_auc"])
        lines.append(
            f"| `{trial['strategy']}` | {trial['dropped_count']} | {trial['feature_count']} | "
            f"{trial['oof_roc_auc']:.6f} | {delta_unpruned:+.6f} | "
            f"{trial['std_fold_roc_auc']:.6f} | {trial['adopted']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Persisted FE v2 Dataset Versions",
            "",
            "| Dataset | Path | Shape | SHA-256 |",
            "| :--- | :--- | :--- | :--- |",
            f"| `train_fe_v2` | `{train_meta['train_fe_v2_path']}` | `{train_meta['train_fe_v2_shape']}` | `{train_meta['train_fe_v2_sha256']}` |",
            f"| `test_fe_v2` | `{test_meta['test_fe_v2_path']}` | `{test_meta['test_fe_v2_shape']}` | `{test_meta['test_fe_v2_sha256']}` |",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for FE v2 consolidation."""
    parser = argparse.ArgumentParser(description="Consolidate promoted ablations and run C1 pruning.")
    parser.add_argument(
        "--run-name",
        type=str,
        default="fe_v2_consolidated",
        help="MLflow run name for the consolidated FE v2 pipeline.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Execute Phase 3 FE v2 consolidation, C1 pruning, MLflow logging, and artifact persistence."""
    args = _parse_args(argv)
    baseline_auc, baseline_std = load_baseline_benchmark()
    reports = load_ablation_reports()

    train_base = pl.read_parquet(BASE_TRAIN_FE_PATH)
    test_base = pl.read_parquet(BASE_TEST_FE_PATH)

    train_v2_unpruned, test_v2_unpruned, promoted_ids, added_features = apply_promoted_ablations(
        train_df=train_base,
        test_df=test_base,
        reports=reports,
    )

    unpruned_result = evaluate_ablation_candidate(
        experiment_id="FE_v2_unpruned",
        train_candidate=train_v2_unpruned,
        added_features=added_features,
        run_name=f"{args.run_name}_unpruned",
    )

    # C1 Feature Pruning: compute 5-fold OOF mean gain importance and test conservative thresholds
    gain_importances = compute_oof_gain_importances(train_v2_unpruned, seed=42, n_splits=5)
    original_cols = set(pl.read_parquet_schema(RAW_TRAIN_PATH).keys()) if RAW_TRAIN_PATH.is_file() else set()
    predictor_cols = [c for c in train_v2_unpruned.columns if c not in {"SK_ID_CURR", "TARGET"}]

    c1_trials: list[dict[str, Any]] = []
    best_pruned_train: pl.DataFrame | None = None
    best_pruned_test: pl.DataFrame | None = None
    best_pruned_result: dict[str, Any] | None = None

    for strategy in ("zero_gain", "bottom_pct_non_original"):
        drop_cols = select_features_to_prune(
            feature_cols=predictor_cols,
            gain_importances=gain_importances,
            original_cols=original_cols,
            strategy=strategy,
            bottom_pct=0.10,
        )
        if not drop_cols:
            continue

        train_pruned = train_v2_unpruned.drop(drop_cols)
        test_pruned = test_v2_unpruned.drop(drop_cols)
        remaining_added = [c for c in added_features if c not in set(drop_cols)]

        pruned_eval = evaluate_ablation_candidate(
            experiment_id=f"C1_{strategy}",
            train_candidate=train_pruned,
            added_features=remaining_added,
            run_name=f"{args.run_name}_c1_{strategy}",
        )
        adopted = should_adopt_pruned(
            unpruned_auc=float(unpruned_result["oof_roc_auc"]),
            unpruned_std=float(unpruned_result["std_fold_roc_auc"]),
            pruned_auc=float(pruned_eval["oof_roc_auc"]),
            pruned_std=float(pruned_eval["std_fold_roc_auc"]),
        )
        c1_trials.append(
            {
                "strategy": strategy,
                "dropped_count": len(drop_cols),
                "dropped_cols": drop_cols,
                "feature_count": int(pruned_eval["feature_count"]),
                "oof_roc_auc": float(pruned_eval["oof_roc_auc"]),
                "std_fold_roc_auc": float(pruned_eval["std_fold_roc_auc"]),
                "adopted": adopted,
            }
        )
        if adopted and (
            best_pruned_result is None
            or should_adopt_pruned(
                unpruned_auc=float(best_pruned_result["oof_roc_auc"]),
                unpruned_std=float(best_pruned_result["std_fold_roc_auc"]),
                pruned_auc=float(pruned_eval["oof_roc_auc"]),
                pruned_std=float(pruned_eval["std_fold_roc_auc"]),
            )
        ):
            best_pruned_train = train_pruned
            best_pruned_test = test_pruned
            best_pruned_result = pruned_eval

    c1_adopted = best_pruned_result is not None
    final_train = best_pruned_train if best_pruned_train is not None else train_v2_unpruned
    final_test = best_pruned_test if best_pruned_test is not None else test_v2_unpruned
    final_result = best_pruned_result if best_pruned_result is not None else unpruned_result

    OUT_TRAIN_FE_V2_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEST_FE_V2_PATH.parent.mkdir(parents=True, exist_ok=True)

    with init_mlflow_run(run_name=args.run_name, tags={"stage": "fe_v2_consolidation"}) as _:
        final_train.write_parquet(OUT_TRAIN_FE_V2_PATH)
        final_test.write_parquet(OUT_TEST_FE_V2_PATH)

        train_meta = log_dataset_version(final_train, OUT_TRAIN_FE_V2_PATH, "train_fe_v2")
        test_meta = log_dataset_version(final_test, OUT_TEST_FE_V2_PATH, "test_fe_v2")

        mlflow.log_params(
            {
                "promoted_ablations": json.dumps(promoted_ids),
                "c1_adopted": c1_adopted,
                "final_feature_count": int(final_result["feature_count"]),
                "unpruned_feature_count": int(unpruned_result["feature_count"]),
            }
        )
        mlflow.log_metrics(
            {
                "baseline_oof_roc_auc": float(baseline_auc),
                "unpruned_oof_roc_auc": float(unpruned_result["oof_roc_auc"]),
                "consolidated_oof_roc_auc": float(final_result["oof_roc_auc"]),
                "consolidated_std_fold_roc_auc": float(final_result["std_fold_roc_auc"]),
                "delta_vs_baseline_auc": float(final_result["oof_roc_auc"]) - float(baseline_auc),
            }
        )

        ablation_rows = [
            {
                "label": aid,
                "oof_roc_auc": reports[aid]["oof_roc_auc"],
                "verdict": reports[aid]["verdict"],
            }
            for aid in ("A1", "A2", "B1", "B2")
        ]
        ablation_rows.append(
            {
                "label": "FE v2 Final",
                "oof_roc_auc": final_result["oof_roc_auc"],
                "verdict": "ADOPTED" if c1_adopted else "CONSERVED",
            }
        )
        fig = build_ablation_waterfall_figure(baseline_auc=baseline_auc, ablation_rows=ablation_rows)
        log_figures_as_artifacts({"01_ablation_waterfall_oof_auc": fig})

        summary_md = format_fe_v2_summary(
            baseline_auc=baseline_auc,
            baseline_std=baseline_std,
            reports=reports,
            promoted_ids=promoted_ids,
            unpruned_result=unpruned_result,
            c1_trials=c1_trials,
            c1_adopted=c1_adopted,
            final_result=final_result,
            train_meta=train_meta,
            test_meta=test_meta,
        )
        write_and_log_artifact(summary_md, OUT_SUMMARY_PATH)

    print(
        f"FE v2 Consolidated: OOF ROC-AUC={final_result['oof_roc_auc']:.6f} "
        f"(std={final_result['std_fold_roc_auc']:.6f}), "
        f"train_shape={final_train.shape}, test_shape={final_test.shape}, "
        f"train_sha256={compute_file_sha256(OUT_TRAIN_FE_V2_PATH)}"
    )


if __name__ == "__main__":
    main()
