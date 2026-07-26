import platform
from pathlib import Path
from typing import Annotated

import typer

from coursepulse.config import Settings
from coursepulse.data.download import OULAD_SHA256, OULAD_URL, download_dataset
from coursepulse.data.validate import validate_oulad

app = typer.Typer(no_args_is_help=True)
data_app = typer.Typer(no_args_is_help=True)
app.add_typer(data_app, name="data")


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
