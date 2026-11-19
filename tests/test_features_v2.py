"""Unit and integration tests for src/features_v2.py, FE v2 parquets, and reports/fe_v2_summary.md."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features_v2 import (
    OUT_SUMMARY_PATH,
    OUT_TEST_FE_V2_PATH,
    OUT_TRAIN_FE_V2_PATH,
    apply_promoted_ablations,
    select_features_to_prune,
    should_adopt_pruned,
)


def test_no_pandas_in_features_v2() -> None:
    """Verify src/features_v2.py strictly uses Polars/NumPy and never imports pandas."""
    source = (PROJECT_ROOT / "src" / "features_v2.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_modules.append(node.module)
    assert all("pandas" not in mod for mod in imported_modules)


def test_apply_promoted_ablations_only_runs_promoted() -> None:
    """Verify apply_promoted_ablations executes only generators with verdict == 'PROMOTED'."""
    train_df = pl.DataFrame({"SK_ID_CURR": [1, 2], "TARGET": [0, 1], "X": [10.0, 20.0]})
    test_df = pl.DataFrame({"SK_ID_CURR": [3, 4], "X": [30.0, 40.0]})

    called: list[str] = []

    def gen_a(tr: pl.DataFrame, te: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
        called.append("A")
        return tr.with_columns(pl.lit(1.0).alias("FEAT_A")), te.with_columns(pl.lit(1.0).alias("FEAT_A")), ["FEAT_A"]

    def gen_b(tr: pl.DataFrame, te: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
        called.append("B")
        return tr.with_columns(pl.lit(2.0).alias("FEAT_B")), te.with_columns(pl.lit(2.0).alias("FEAT_B")), ["FEAT_B"]

    specs = (
        ("A1", Path("unused_a.json"), gen_a),
        ("B1", Path("unused_b.json"), gen_b),
    )
    reports = {
        "A1": {"verdict": "REJECTED"},
        "B1": {"verdict": "PROMOTED"},
    }

    tr_out, te_out, promoted_ids, added = apply_promoted_ablations(
        train_df=train_df,
        test_df=test_df,
        reports=reports,
        specs=specs,
    )

    assert called == ["B"]
    assert promoted_ids == ["B1"]
    assert added == ["FEAT_B"]
    assert "FEAT_B" in tr_out.columns and "FEAT_B" in te_out.columns
    assert "FEAT_A" not in tr_out.columns and "FEAT_A" not in te_out.columns


def test_select_features_to_prune() -> None:
    """Verify zero_gain and bottom_pct_non_original pruning selection."""
    feature_cols = ["ORIG_1", "ORIG_2", "ENG_ZERO", "ENG_LOW", "ENG_HIGH"]
    gains = {
        "ORIG_1": 0.0,
        "ORIG_2": 50.0,
        "ENG_ZERO": 0.0,
        "ENG_LOW": 1.5,
        "ENG_HIGH": 100.0,
    }
    original_cols = {"ORIG_1", "ORIG_2"}

    zero_drop = select_features_to_prune(
        feature_cols=feature_cols,
        gain_importances=gains,
        original_cols=original_cols,
        strategy="zero_gain",
    )
    assert zero_drop == ["ORIG_1", "ENG_ZERO"]

    bottom_drop = select_features_to_prune(
        feature_cols=feature_cols,
        gain_importances=gains,
        original_cols=original_cols,
        strategy="bottom_pct_non_original",
        bottom_pct=0.34,  # floor(3 * 0.34) = 1 -> ENG_ZERO (+ zero-gain ORIG_1)
    )
    assert set(bottom_drop) == {"ORIG_1", "ENG_ZERO"}


def test_should_adopt_pruned_criteria() -> None:
    """Verify C1 adoption rule: higher AUC, or equal AUC with lower fold std."""
    assert should_adopt_pruned(0.7590, 0.0032, 0.7591, 0.0035) is True
    assert should_adopt_pruned(0.7590, 0.0032, 0.7590, 0.0030) is True
    assert should_adopt_pruned(0.7590, 0.0032, 0.7590, 0.0033) is False
    assert should_adopt_pruned(0.7590, 0.0032, 0.7589, 0.0020) is False


def test_fe_v2_parquets_alignment_zero_infs_and_no_loose_pngs() -> None:
    """Verify persisted train_fe_v2 / test_fe_v2 shapes, alignment, zero infs, and zero loose PNGs."""
    train_path = PROJECT_ROOT / OUT_TRAIN_FE_V2_PATH
    test_path = PROJECT_ROOT / OUT_TEST_FE_V2_PATH
    summary_path = PROJECT_ROOT / OUT_SUMMARY_PATH

    assert train_path.is_file() and train_path.stat().st_size > 0
    assert test_path.is_file() and test_path.stat().st_size > 0
    assert summary_path.is_file() and summary_path.stat().st_size > 0

    train_df = pl.read_parquet(train_path)
    test_df = pl.read_parquet(test_path)

    assert train_df.height == 171202
    assert test_df.height == 61500
    assert "TARGET" in train_df.columns
    assert "TARGET" not in test_df.columns

    train_predictor_cols = [c for c in train_df.columns if c != "TARGET"]
    assert train_predictor_cols == test_df.columns

    for name, df in (("train_fe_v2", train_df), ("test_fe_v2", test_df)):
        float_cols = [c for c, dt in df.schema.items() if dt.is_float()]
        for col in float_cols:
            arr = df[col].to_numpy()
            assert not np.isinf(arr).any(), f"Found infinite values in {name}.{col}"

    loose_pngs = [
        p
        for p in PROJECT_ROOT.glob("*.png")
    ] + [
        p
        for p in PROJECT_ROOT.glob("*/*.png")
        if ".venv" not in p.parts and "mlruns" not in p.parts
    ]
    assert loose_pngs == [], f"Found loose PNG files: {loose_pngs}"

    summary_text = summary_path.read_text(encoding="utf-8")
    for token in ("A1", "A2", "B1", "B2", "C1", "train_fe_v2", "test_fe_v2"):
        assert token in summary_text
