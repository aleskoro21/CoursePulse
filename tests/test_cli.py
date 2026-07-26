from typer.testing import CliRunner

from coursepulse.cli import app


def test_doctor_reports_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("COURSEPULSE_DATA_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("COURSEPULSE_ARTIFACT_DIR", str(tmp_path / "artifacts"))

    result = CliRunner().invoke(app, ["doctor"])

    assert result.exit_code == 0
    assert "Python 3.11+" in result.stdout
    assert str(tmp_path / "raw") in result.stdout
    assert str(tmp_path / "artifacts") in result.stdout
