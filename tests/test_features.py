"""Unit and integration tests for src/features.py, data/processed/*.parquet, and reports/fe_summary.md."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import ANOMALY_DAYS_EMPLOYED, build_features, parse_args
from src.utils.mlflow_tracking import compute_file_sha256


def _make_synthetic_raw_df(n_rows: int = 30, include_target: bool = True, seed: int = 42) -> pl.DataFrame:
    """Create a synthetic raw Home Credit DataFrame in Polars for unit testing."""
    rng = np.random.default_rng(seed)

    days_employed = rng.integers(-4000, -100, size=n_rows).tolist()
    days_employed[0] = ANOMALY_DAYS_EMPLOYED
    days_employed[1] = 15  # positive days anomaly (> 0)

    data: dict[str, list[object]] = {
        "SK_ID_CURR": list(range(100000, 100000 + n_rows)),
        "NAME_CONTRACT_TYPE": ["Cash loans" if i % 3 != 0 else "Revolving loans" for i in range(n_rows)],
        "CODE_GENDER": ["F" if i % 2 == 0 else "M" for i in range(n_rows)],
        "CNT_CHILDREN": rng.integers(0, 3, size=n_rows).tolist(),
        "AMT_INCOME_TOTAL": rng.uniform(50000.0, 250000.0, size=n_rows).tolist(),
        "AMT_CREDIT": rng.uniform(100000.0, 900000.0, size=n_rows).tolist(),
        "AMT_ANNUITY": rng.uniform(10000.0, 45000.0, size=n_rows).tolist(),
        "AMT_GOODS_PRICE": rng.uniform(90000.0, 850000.0, size=n_rows).tolist(),
        "NAME_INCOME_TYPE": ["Working" if i % 2 == 0 else "Pensioner" for i in range(n_rows)],
        "NAME_EDUCATION_TYPE": [
            "Secondary / secondary special" if i % 2 == 0 else "Higher education"
            for i in range(n_rows)
        ],
        "NAME_FAMILY_STATUS": ["Married" if i % 2 == 0 else "Single / not married" for i in range(n_rows)],
        "NAME_HOUSING_TYPE": ["House / apartment" for _ in range(n_rows)],
        "REGION_POPULATION_RELATIVE": rng.uniform(0.005, 0.05, size=n_rows).tolist(),
        "DAYS_BIRTH": rng.integers(-22000, -8000, size=n_rows).tolist(),
        "DAYS_EMPLOYED": days_employed,
        "DAYS_REGISTRATION": rng.uniform(-10000.0, -50.0, size=n_rows).tolist(),
        "DAYS_ID_PUBLISH": rng.integers(-6000, -10, size=n_rows).tolist(),
        "OWN_CAR_AGE": [None if i % 2 == 0 else float(rng.integers(1, 15)) for i in range(n_rows)],
        "FLAG_MOBIL": [1 for _ in range(n_rows)],
        "FLAG_EMP_PHONE": [1 if i % 2 == 0 else 0 for i in range(n_rows)],
        "FLAG_WORK_PHONE": [1 if i % 3 == 0 else 0 for i in range(n_rows)],
        "OCCUPATION_TYPE": ["Laborers" if i % 2 == 0 else "Core staff" for i in range(n_rows)],
        "CNT_FAM_MEMBERS": rng.uniform(1.0, 4.0, size=n_rows).tolist(),
        "REGION_RATING_CLIENT": rng.integers(1, 4, size=n_rows).tolist(),
        "ORGANIZATION_TYPE": ["Business Entity Type 3" if i % 2 == 0 else "XNA" for i in range(n_rows)],
        "EXT_SOURCE_1": [None if i % 3 == 0 else float(rng.uniform(0.1, 0.9)) for i in range(n_rows)],
        "EXT_SOURCE_2": rng.uniform(0.1, 0.9, size=n_rows).tolist(),
        "EXT_SOURCE_3": [None if i % 4 == 0 else float(rng.uniform(0.1, 0.9)) for i in range(n_rows)],
        "AMT_REQ_CREDIT_BUREAU_HOUR": [None if i % 5 == 0 else 0.0 for i in range(n_rows)],
        "AMT_REQ_CREDIT_BUREAU_MON": [None if i % 5 == 0 else 1.0 for i in range(n_rows)],
        "AMT_REQ_CREDIT_BUREAU_QRT": [None if i % 5 == 0 else 1.0 for i in range(n_rows)],
        "AMT_REQ_CREDIT_BUREAU_YEAR": [None if i % 5 == 0 else 2.0 for i in range(n_rows)],
        "DAYS_LAST_PHONE_CHANGE": rng.uniform(-2500.0, 0.0, size=n_rows).tolist(),
    }

    if include_target:
        targets = [1 if i % 4 == 0 else 0 for i in range(n_rows)]
        data["TARGET"] = targets

    return pl.DataFrame(data)


def test_zero_test_set_leakage_and_anomaly_cleaning_unit() -> None:
    """Verify build_features converts DAYS_EMPLOYED==365243 to null, produces 0 infs, and has 0 test leakage."""
    train_raw = _make_synthetic_raw_df(n_rows=40, include_target=True, seed=10)
    test_raw_a = _make_synthetic_raw_df(n_rows=15, include_target=False, seed=20)

    # Create a drastically perturbed test set B (with rows 0..4 identical to test_raw_a, and rows 5..14 extreme)
    test_raw_b = test_raw_a.with_columns(
        [
            pl.when(pl.int_range(0, pl.len()) >= 5)
            .then(pl.lit(99999999.0))
            .otherwise(pl.col("AMT_INCOME_TOTAL"))
            .alias("AMT_INCOME_TOTAL"),
            pl.when(pl.int_range(0, pl.len()) >= 5)
            .then(pl.lit("UnseenCategoryXYZ"))
            .otherwise(pl.col("OCCUPATION_TYPE"))
            .alias("OCCUPATION_TYPE"),
            pl.when(pl.int_range(0, pl.len()) >= 5)
            .then(pl.lit(0.0))
            .otherwise(pl.col("AMT_GOODS_PRICE"))
            .alias("AMT_GOODS_PRICE"),  # division by 0 -> inf -> sanitized to null
        ]
    )

    train_fe_a, test_fe_a, _ = build_features(train_raw, test_raw_a, n_splits=5, random_state=42)
    train_fe_b, test_fe_b, _ = build_features(train_raw, test_raw_b, n_splits=5, random_state=42)

    # 1. Zero test-to-train leakage: train_fe must be bit-for-bit identical regardless of test_df
    assert train_fe_a.equals(train_fe_b)

    # 2. Zero row-to-row test leakage: rows 0..4 of test_fe_a and test_fe_b must be identical
    assert test_fe_a.head(5).equals(test_fe_b.head(5))

    # 3. DAYS_EMPLOYED == 365243 converted to DAYS_EMPLOYED_ANOM == 1 and null in DAYS_EMPLOYED / EMPLOYED_YEARS
    assert train_fe_a["DAYS_EMPLOYED_ANOM"][0] == 1
    assert train_fe_a["DAYS_EMPLOYED"][0] is None
    assert train_fe_a["EMPLOYED_YEARS"][0] is None
    # Row 1 had DAYS_EMPLOYED = 15 (> 0), which must also be converted to null
    assert train_fe_a["DAYS_EMPLOYED"][1] is None
    assert train_fe_a["DAYS_EMPLOYED_ANOM"][1] == 0

    # 4. Zero infinite values even when AMT_GOODS_PRICE == 0.0 in test_raw_b
    for df in (train_fe_a, test_fe_a, test_fe_b):
        for col, dtype in df.schema.items():
            if dtype in (pl.Float32, pl.Float64):
                inf_count = int(df[col].is_infinite().sum())
                assert inf_count == 0, f"Column {col} contains {inf_count} infinite values"


def test_processed_parquet_datasets_exist_shapes_and_schema_alignment() -> None:
    """Verify data/processed/train_fe.parquet (171,202 rows) and test_fe.parquet (61,500 rows) exist and align."""
    train_pq = PROJECT_ROOT / "data" / "processed" / "train_fe.parquet"
    test_pq = PROJECT_ROOT / "data" / "processed" / "test_fe.parquet"

    assert train_pq.is_file() and train_pq.stat().st_size > 0
    assert test_pq.is_file() and test_pq.stat().st_size > 0

    train_fe = pl.read_parquet(train_pq)
    test_fe = pl.read_parquet(test_pq)

    assert train_fe.height == 171202
    assert test_fe.height == 61500
    assert "TARGET" in train_fe.columns
    assert "TARGET" not in test_fe.columns
    assert train_fe.width == test_fe.width + 1
    assert train_fe.width >= 100

    train_feature_cols = [c for c in train_fe.columns if c != "TARGET"]
    assert train_feature_cols == test_fe.columns

    for col in test_fe.columns:
        assert train_fe.schema[col] == test_fe.schema[col], (
            f"Dtype mismatch on {col}: {train_fe.schema[col]} vs {test_fe.schema[col]}"
        )

    # Check DAYS_EMPLOYED anomaly treatment on full dataset
    assert int(train_fe["DAYS_EMPLOYED_ANOM"].sum()) == 30898
    assert int(test_fe["DAYS_EMPLOYED_ANOM"].sum()) == 10565
    assert int((train_fe["DAYS_EMPLOYED"] == ANOMALY_DAYS_EMPLOYED).sum()) == 0
    assert int((test_fe["DAYS_EMPLOYED"] == ANOMALY_DAYS_EMPLOYED).sum()) == 0
    assert int((train_fe["DAYS_EMPLOYED"] > 0).sum()) == 0
    assert int((test_fe["DAYS_EMPLOYED"] > 0).sum()) == 0

    # Check zero infinite values across all floating-point columns in train_fe and test_fe
    for name, df in (("train_fe", train_fe), ("test_fe", test_fe)):
        float_cols = [c for c, dtype in df.schema.items() if dtype in (pl.Float32, pl.Float64)]
        inf_counts = df.select(
            [pl.col(c).is_infinite().sum().alias(c) for c in float_cols]
        ).row(0, named=True)
        for col, cnt in inf_counts.items():
            assert cnt == 0, f"{name}.{col} has {cnt} infinite values"


def test_fe_summary_report_exists_and_contains_hashes() -> None:
    """Verify reports/fe_summary.md exists and documents SHA-256 hashes, catalog, and top 25 univariate AUCs."""
    report_path = PROJECT_ROOT / "reports" / "fe_summary.md"
    assert report_path.is_file() and report_path.stat().st_size > 0

    content = report_path.read_text(encoding="utf-8")
    train_fe_sha = compute_file_sha256(PROJECT_ROOT / "data" / "processed" / "train_fe.parquet")
    test_fe_sha = compute_file_sha256(PROJECT_ROOT / "data" / "processed" / "test_fe.parquet")

    assert train_fe_sha in content
    assert test_fe_sha in content
    assert "## 1. Dataset Versioning & SHA-256 Hashes" in content
    assert "## 2. Feature Catalog by Domain Block" in content
    assert "## 3. Top 25 Features by Univariate ROC-AUC" in content
    assert "## 4. Anti-Leakage & Data Integrity Guarantees" in content
    assert "EXT_SOURCE_WEIGHTED" in content
    assert "CREDIT_TO_ANNUITY_RATIO" in content
    assert "DAYS_EMPLOYED_ANOM" in content


def test_parse_args_defaults() -> None:
    """Verify CLI parser defaults match specification."""
    args = parse_args([])
    assert args.run_name == "fe_domain_v1"
    assert args.raw_dir == "data/raw"
    assert args.processed_dir == "data/processed"


def test_no_loose_png_files_in_repo() -> None:
    """Verify zero loose .png files exist in the repository root or depth <= 2."""
    loose_pngs: list[Path] = list(PROJECT_ROOT.glob("*.png"))
    for path in PROJECT_ROOT.glob("*/*.png"):
        if path.parts[-2] not in {"mlruns", "mlartifacts", ".venv"}:
            loose_pngs.append(path)
    assert loose_pngs == [], f"Found unexpected loose PNG files: {loose_pngs}"
