"""Unit tests for src.utils.mlflow_tracking using Polars and pytest."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import mlflow
import polars as pl

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.mlflow_tracking import (
    compute_file_sha256,
    ensure_raw_parquet_datasets,
    init_mlflow_run,
    log_dataset_version,
    log_existing_file_artifact,
    log_figures_as_artifacts,
    write_and_log_artifact,
)

matplotlib.use("Agg")


def test_compute_file_sha256(tmp_path: Path) -> None:
    sample_file = tmp_path / "sample.bin"
    payload = b"home-credit-polars-sha256-test" * 5000
    sample_file.write_bytes(payload)

    expected = hashlib.sha256(payload).hexdigest()
    assert compute_file_sha256(sample_file) == expected


def test_ensure_raw_parquet_datasets_and_log_version(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    raw_dir = tmp_path / "data" / "raw"
    input_dir.mkdir(parents=True)

    train_df = pl.DataFrame(
        {
            "SK_ID_CURR": [100001, 100002, 100003],
            "TARGET": [0, 1, 0],
            "AMT_INCOME_TOTAL": [135000.0, 270000.0, 90000.0],
        }
    )
    test_df = pl.DataFrame(
        {
            "SK_ID_CURR": [200001, 200002],
            "AMT_INCOME_TOTAL": [180000.0, 112500.0],
        }
    )
    sub_df = pl.DataFrame(
        {
            "SK_ID_CURR": [200001, 200002],
            "TARGET": [0.5, 0.5],
        }
    )

    train_df.write_csv(input_dir / "train.csv")
    test_df.write_csv(input_dir / "test.csv")
    sub_df.write_csv(input_dir / "sample_submission.csv")

    parquet_paths = ensure_raw_parquet_datasets(input_dir=input_dir, raw_dir=raw_dir)
    assert set(parquet_paths.keys()) == {"train", "test", "sample_submission"}
    for name, pq_path in parquet_paths.items():
        assert pq_path.is_file(), f"Missing parquet for {name}"

    loaded_train = pl.read_parquet(parquet_paths["train"])
    assert loaded_train.shape == (3, 3)

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    with init_mlflow_run(
        run_name="test-dataset-versioning",
        experiment_name="test-exp",
        tracking_uri=tracking_uri,
        tags={"stage": "unit_test"},
    ) as run:
        meta = log_dataset_version(
            df=loaded_train,
            file_path=parquet_paths["train"],
            dataset_name="train",
        )
        run_id = run.info.run_id

    expected_sha = compute_file_sha256(parquet_paths["train"])
    assert meta["train_sha256"] == expected_sha
    assert meta["train_rows"] == 3
    assert meta["train_cols"] == 3
    assert meta["train_shape"] == "3x3"

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    fetched_run = client.get_run(run_id)
    params = fetched_run.data.params
    assert params["train_sha256"] == expected_sha
    assert params["train_path"] == str(parquet_paths["train"])
    assert params["train_rows"] == "3"
    assert params["train_cols"] == "3"
    assert params["train_shape"] == "3x3"


def test_log_figures_and_write_artifacts_without_loose_pngs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    fig1, ax1 = plt.subplots()
    ax1.plot([0, 1], [0, 1])
    ax1.set_title("Dummy ROC")

    fig2, ax2 = plt.subplots()
    ax2.bar(["0", "1"], [90, 10])
    ax2.set_title("Target Balance")

    report_path = tmp_path / "reports" / "eda_summary.md"
    sub_path = tmp_path / "output" / "submission.csv"
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"SK_ID_CURR": [1, 2], "TARGET": [0.1, 0.2]}).write_csv(sub_path)

    with init_mlflow_run(
        run_name="test-artifacts",
        experiment_name="test-exp-artifacts",
        tracking_uri=tracking_uri,
    ) as run:
        logged_figs = log_figures_as_artifacts(
            {"dummy_roc": fig1, "target_balance": fig2},
            artifact_subdir="plots",
        )
        written_report = write_and_log_artifact(
            "# EDA Summary\nAll clean.",
            output_path=report_path,
            artifact_subdir="reports",
        )
        logged_sub = log_existing_file_artifact(
            file_path=sub_path,
            artifact_subdir="submissions",
        )
        run_id = run.info.run_id

    assert logged_figs == ["dummy_roc.png", "target_balance.png"]
    assert written_report.is_file()
    assert written_report.read_text(encoding="utf-8") == "# EDA Summary\nAll clean."
    assert logged_sub == sub_path

    # Ensure zero loose .png files remain in the working directory outside MLflow storage
    loose_pngs = [
        p
        for p in tmp_path.rglob("*.png")
        if "mlruns" not in p.parts and "mlartifacts" not in p.parts
    ]
    assert loose_pngs == []

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    plot_artifacts = {a.path for a in client.list_artifacts(run_id, path="plots")}
    assert "plots/dummy_roc.png" in plot_artifacts
    assert "plots/target_balance.png" in plot_artifacts

    report_artifacts = {a.path for a in client.list_artifacts(run_id, path="reports")}
    assert "reports/eda_summary.md" in report_artifacts

    sub_artifacts = {a.path for a in client.list_artifacts(run_id, path="submissions")}
    assert "submissions/submission.csv" in sub_artifacts
