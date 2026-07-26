from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from coursepulse.warehouse.build import build_warehouse


@pytest.fixture
def demo_database(demo_data_dir: Path, tmp_path: Path) -> Path:
    database = tmp_path / "coursepulse.duckdb"
    build_warehouse(demo_data_dir, database)
    return database


@pytest.fixture
def demo_artifact_dir(demo_database: Path, tmp_path: Path) -> Path:
    import duckdb

    from coursepulse.modeling.features import load_model_frame
    from coursepulse.modeling.train import fit_churn_model, save_model_artifacts

    with duckdb.connect(str(demo_database), read_only=True) as connection:
        frame = load_model_frame(connection)
    model, report = fit_churn_model(frame)
    artifact_dir = tmp_path / "artifacts"
    save_model_artifacts(model, report, artifact_dir)
    return artifact_dir


def test_demo_app_renders_without_exception(
    monkeypatch: pytest.MonkeyPatch, demo_database: Path
) -> None:
    monkeypatch.setenv("COURSEPULSE_DATABASE", str(demo_database))
    app_path = Path(__file__).parents[1] / "src/coursepulse/app.py"
    app = AppTest.from_file(app_path)
    app.run(timeout=20)

    assert not app.exception
    assert app.title[0].value == "CoursePulse"
    assert any("Воронка" in item.value for item in app.radio)


def test_all_analytical_pages_render(
    monkeypatch: pytest.MonkeyPatch,
    demo_database: Path,
    demo_artifact_dir: Path,
) -> None:
    monkeypatch.setenv("COURSEPULSE_DATABASE", str(demo_database))
    monkeypatch.setenv("COURSEPULSE_ARTIFACT_DIR", str(demo_artifact_dir))
    app_path = Path(__file__).parents[1] / "src/coursepulse/app.py"
    app = AppTest.from_file(app_path).run(timeout=20)

    for page in ("Обзор", "Воронка", "Удержание", "Сегменты", "Риск ухода"):
        app.radio[0].set_value(page).run(timeout=20)
        assert not app.exception, page
