import platform

import typer

from coursepulse.config import Settings

app = typer.Typer(no_args_is_help=True)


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
