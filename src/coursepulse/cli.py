import platform
from pathlib import Path
from typing import Annotated

import duckdb
import typer

from coursepulse.config import Settings
from coursepulse.data.download import OULAD_SHA256, OULAD_URL, download_dataset
from coursepulse.data.validate import validate_oulad
from coursepulse.modeling.features import InsufficientPresentationsError, load_model_frame
from coursepulse.modeling.train import fit_churn_model, save_model_artifacts
from coursepulse.warehouse.build import build_warehouse

app = typer.Typer(no_args_is_help=True)
data_app = typer.Typer(no_args_is_help=True)
warehouse_app = typer.Typer(no_args_is_help=True)
model_app = typer.Typer(no_args_is_help=True)
app.add_typer(data_app, name="data")
app.add_typer(warehouse_app, name="warehouse")
app.add_typer(model_app, name="model")


@app.callback()
def main() -> None:
    """CoursePulse command-line tools."""


@app.command()
def doctor() -> None:
    settings = Settings.from_env()
    typer.echo("Python 3.11+")
    typer.echo(f"Runtime: {platform.python_version()}")
    typer.echo(f"Data: {settings.data_dir}")
    typer.echo(f"Artifacts: {settings.artifact_dir}")


@data_app.command("download")
def download_command(
    url: str = OULAD_URL,
    sha256: str = OULAD_SHA256,
) -> None:
    """Download and validate the official OULAD source."""
    destination = download_dataset(Settings.from_env().data_dir, url, sha256)
    typer.echo(f"Downloaded validated OULAD data to {destination}")


@data_app.command("validate")
def validate_command(
    source: Annotated[
        Path | None, typer.Option("--source", help="Directory containing OULAD CSV files.")
    ] = None,
) -> None:
    """Validate an existing OULAD CSV directory."""
    report = validate_oulad(source or Settings.from_env().data_dir)
    typer.echo(f"Validated {report.files} files")
    for filename, row_count in report.rows.items():
        typer.echo(f"{filename}: {row_count}")


@warehouse_app.command("build")
def build_warehouse_command(
    source: Annotated[
        Path | None, typer.Option("--source", help="Directory containing OULAD CSV files.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", help="Destination DuckDB database file.")
    ] = None,
) -> None:
    """Build analytical DuckDB tables from validated OULAD CSV files."""
    settings = Settings.from_env()
    report = build_warehouse(
        source or settings.data_dir,
        output or settings.artifact_dir / "coursepulse.duckdb",
    )
    typer.echo(f"Student-course rows: {report.student_courses}")
    typer.echo(f"Weekly activity rows: {report.weekly_rows}")
    typer.echo(f"Database: {report.database_path}")


@model_app.command("train")
def train_model_command(
    database: Annotated[
        Path | None, typer.Option("--database", help="DuckDB warehouse database file.")
    ] = None,
    module: Annotated[
        str | None, typer.Option("--module", help="Course module to train and evaluate.")
    ] = None,
) -> None:
    """Train one course model using its latest presentation as holdout."""
    settings = Settings.from_env()
    database_path = database or settings.artifact_dir / "coursepulse.duckdb"
    with duckdb.connect(str(database_path), read_only=True) as connection:
        frame = load_model_frame(connection)
    if module is not None:
        frame = frame.loc[frame["code_module"] == module].copy()
    try:
        model, report = fit_churn_model(frame)
    except (InsufficientPresentationsError, ValueError) as error:
        raise typer.BadParameter(f"Model unavailable: {error}") from error
    model_path, report_path = save_model_artifacts(model, report, settings.artifact_dir)
    typer.echo(f"Model: {model_path}")
    typer.echo(f"Report: {report_path}")
