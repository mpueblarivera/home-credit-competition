"""Experimentation and atomic ablation harness package."""

from src.experiments.ablation_harness import (
    DEFAULT_BASELINE_OOF_ROC_AUC,
    DEFAULT_BASELINE_STD_FOLD_ROC_AUC,
    decide_promotion,
    evaluate_ablation_candidate,
    evaluate_slice_lift,
    load_baseline_benchmark,
)

__all__ = [
    "DEFAULT_BASELINE_OOF_ROC_AUC",
    "DEFAULT_BASELINE_STD_FOLD_ROC_AUC",
    "decide_promotion",
    "evaluate_ablation_candidate",
    "evaluate_slice_lift",
    "load_baseline_benchmark",
]
