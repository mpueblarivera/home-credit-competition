"""MLflow tracking and Polars dataset versioning utilities."""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import mlflow
import polars as pl

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hash of a file on disk using 64KB streaming chunks."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found for hashing: {file_path}")

    hasher = hashlib.sha256()
    chunk_size = 64 * 1024
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_raw_parquet_datasets(
    input_dir: str | Path = "input",
    raw_dir: str | Path = "data/raw",
) -> dict[str, Path]:
    """Ensure train, test, and sample_submission exist as Parquet files in raw_dir."""
    input_path = Path(input_dir)
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    dataset_names = ("train", "test", "sample_submission")
    parquet_paths: dict[str, Path] = {}

    for name in dataset_names:
        pq_file = raw_path / f"{name}.parquet"
        if not pq_file.exists():
            csv_file = input_path / f"{name}.csv"
            if not csv_file.is_file():
                raise FileNotFoundError(f"Input CSV not found: {csv_file}")
            df = pl.read_csv(csv_file)
            df.write_parquet(pq_file)
        parquet_paths[name] = pq_file

    return parquet_paths


def log_dataset_version(
    df: pl.DataFrame,
    file_path: str | Path,
    dataset_name: str,
) -> dict[str, str | int]:
    """Compute dataset metadata and log to active MLflow run if present."""
    sha256 = compute_file_sha256(file_path)
    metadata: dict[str, str | int] = {
        f"{dataset_name}_path": str(file_path),
        f"{dataset_name}_sha256": sha256,
        f"{dataset_name}_rows": df.height,
        f"{dataset_name}_cols": df.width,
        f"{dataset_name}_shape": f"{df.height}x{df.width}",
    }
    if mlflow.active_run() is not None:
        mlflow.log_params(metadata)
    return metadata


@contextmanager
def init_mlflow_run(
    run_name: str,
    experiment_name: str = "home-credit-default-risk",
    tracking_uri: str | None = None,
    tags: dict[str, str] | None = None,
) -> Generator[mlflow.ActiveRun]:
    """Context manager to configure MLflow tracking URI, experiment, and start a run."""
    resolved_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db"
    mlflow.set_tracking_uri(resolved_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        yield run


def log_figures_as_artifacts(
    figures: dict[str, Figure],
    artifact_subdir: str = "plots",
    dpi: int = 150,
) -> list[str]:
    """Save Matplotlib figures exclusively inside a TemporaryDirectory and log to MLflow."""
    logged_names: list[str] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for name, fig in figures.items():
            filename = f"{name}.png" if not name.endswith(".png") else name
            temp_png_path = tmp_path / filename
            fig.savefig(temp_png_path, dpi=dpi, bbox_inches="tight")
            if mlflow.active_run() is not None:
                mlflow.log_artifact(str(temp_png_path), artifact_path=artifact_subdir)
            plt.close(fig)
            logged_names.append(filename)
    return logged_names


def write_and_log_artifact(
    content: str,
    output_path: str | Path,
    artifact_subdir: str | None = None,
) -> Path:
    """Write text content to an official output path and log it to the active MLflow run."""
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(content, encoding="utf-8")
    if mlflow.active_run() is not None:
        mlflow.log_artifact(str(target_path), artifact_path=artifact_subdir)
    return target_path


def log_existing_file_artifact(
    file_path: str | Path,
    artifact_subdir: str | None = None,
) -> Path:
    """Verify an existing file on disk and log it as an MLflow artifact."""
    target_path = Path(file_path)
    if not target_path.is_file():
        raise FileNotFoundError(f"Artifact file does not exist: {target_path}")
    if mlflow.active_run() is not None:
        mlflow.log_artifact(str(target_path), artifact_path=artifact_subdir)
    return target_path
