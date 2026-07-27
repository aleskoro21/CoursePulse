import json
from pathlib import Path
from typing import Any

import duckdb
import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from coursepulse.modeling.features import FEATURE_COLUMNS
from coursepulse.warehouse.build import build_warehouse

BUILD_COMMAND = (
    "uv run coursepulse warehouse build --source data/demo --output artifacts/coursepulse.duckdb"
)
TRAIN_COMMAND = "uv run coursepulse model train"
INSIGHT_FIELDS = ("Наблюдение:", "Размер аудитории:", "Ограничение:", "Гипотеза:")
PAGE_EXPECTATIONS = {
    "Обзор": "Наибольшая потеря воронки",
    "Воронка": "Переходы между этапами",
    "Удержание": "Кривые крупных когорт",
    "Сегменты": "Размер выборки",
    "Риск ухода": "Временная оценка модели одного курса",
}


class BrokenPredictor:
    """Pickleable predictor with the right columns and a failing scoring call."""

    feature_names_in_ = FEATURE_COLUMNS

    def predict_proba(self, frame: Any) -> Any:
        raise RuntimeError("simulated prediction failure")


def _app_path() -> Path:
    return Path(__file__).parents[1] / "src/coursepulse/app.py"


def _visible_text(app: AppTest) -> str:
    groups = (
        app.title,
        app.header,
        app.subheader,
        app.markdown,
        app.caption,
        app.info,
        app.warning,
        app.error,
    )
    values: list[str] = []
    for group in groups:
        values.extend(str(element.value) for element in group)
    return "\n".join(values)


def _assert_insight_contract(app: AppTest) -> None:
    visible = _visible_text(app)
    for field in INSIGHT_FIELDS:
        assert field in visible


def _open_app(
    monkeypatch: pytest.MonkeyPatch,
    database: Path,
    artifact_dir: Path | None = None,
) -> AppTest:
    monkeypatch.setenv("COURSEPULSE_DATABASE", str(database))
    if artifact_dir is not None:
        monkeypatch.setenv("COURSEPULSE_ARTIFACT_DIR", str(artifact_dir))
    return AppTest.from_file(_app_path()).run(timeout=20)


@pytest.fixture
def demo_database(demo_data_dir: Path, tmp_path: Path) -> Path:
    database = tmp_path / "coursepulse.duckdb"
    build_warehouse(demo_data_dir, database)
    return database


@pytest.fixture
def demo_artifact_dir(demo_database: Path, tmp_path: Path) -> Path:
    from coursepulse.modeling.features import load_model_frame
    from coursepulse.modeling.train import fit_churn_model, save_model_artifacts

    with duckdb.connect(str(demo_database), read_only=True) as connection:
        frame = load_model_frame(connection)
    frame = frame.loc[frame["code_module"] == "AAA"].copy()
    latest = frame.assign(code_presentation="2014J")
    frame = pd.concat([frame, latest], ignore_index=True)
    model, report = fit_churn_model(frame)
    artifact_dir = tmp_path / "artifacts"
    save_model_artifacts(model, report, artifact_dir)
    return artifact_dir


def test_demo_app_renders_without_exception(
    monkeypatch: pytest.MonkeyPatch, demo_database: Path
) -> None:
    app = _open_app(monkeypatch, demo_database)

    assert not app.exception
    assert app.title[0].value == "CoursePulse"
    assert any("Воронка" in item.value for item in app.radio)


def test_clean_start_bootstraps_committed_demo_without_artifacts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    database = tmp_path / "clean" / "coursepulse.duckdb"
    artifact_dir = tmp_path / "clean-artifacts"
    app = _open_app(monkeypatch, database, artifact_dir)

    assert not app.exception
    assert database.is_file()
    app.radio[0].set_value("Риск ухода").run(timeout=20)
    assert "Выберите курс" in _visible_text(app)


def test_all_analytical_pages_render(
    monkeypatch: pytest.MonkeyPatch,
    demo_database: Path,
    demo_artifact_dir: Path,
) -> None:
    assert (demo_artifact_dir / "model/current/model_report.json").is_file()
    assert (demo_artifact_dir / "model/current/churn_model.joblib").is_file()
    app = _open_app(monkeypatch, demo_database, demo_artifact_dir)

    for page, required_content in PAGE_EXPECTATIONS.items():
        app.radio[0].set_value(page).run(timeout=20)
        assert not app.exception, page
        assert any(element.value == page for element in app.header), page
        assert required_content in _visible_text(app), page
        _assert_insight_contract(app)
        assert "id_student" not in _visible_text(app)
        for dataframe in app.dataframe:
            assert "id_student" not in [str(column) for column in dataframe.value.columns]


def test_model_page_distinguishes_global_and_filtered_scopes(
    monkeypatch: pytest.MonkeyPatch,
    demo_database: Path,
    demo_artifact_dir: Path,
) -> None:
    app = _open_app(monkeypatch, demo_database, demo_artifact_dir)
    app.radio[0].set_value("Риск ухода").run(timeout=20)
    assert "Выберите курс AAA" in _visible_text(app)
    assert not app.metric

    app.selectbox[0].set_value("AAA").run(timeout=20)
    visible = _visible_text(app)

    assert not app.exception
    assert "Выбранный сегмент: курс AAA" in visible
    assert "Precision, точность сигналов ухода" in [element.label for element in app.metric]
    assert "Accuracy, общая доля верных ответов" in visible


def test_model_page_refuses_artifact_for_another_course(
    monkeypatch: pytest.MonkeyPatch,
    demo_database: Path,
    demo_artifact_dir: Path,
) -> None:
    app = _open_app(monkeypatch, demo_database, demo_artifact_dir)
    app.selectbox[0].set_value("BBB")
    app.radio[0].set_value("Риск ухода").run(timeout=20)

    assert not app.exception
    assert "обучена для курса AAA" in _visible_text(app)
    assert not app.metric


def test_missing_model_shows_exact_recovery_command(
    monkeypatch: pytest.MonkeyPatch,
    demo_database: Path,
    tmp_path: Path,
) -> None:
    missing_artifacts = tmp_path / "missing-artifacts"
    missing_artifacts.mkdir()
    app = _open_app(monkeypatch, demo_database, missing_artifacts)
    app.selectbox[0].set_value("AAA")
    app.radio[0].set_value("Риск ухода").run(timeout=20)

    assert not app.exception
    assert TRAIN_COMMAND in _visible_text(app)
    _assert_insight_contract(app)


@pytest.mark.parametrize("failure", ["invalid-report", "invalid-model", "prediction"])
def test_invalid_model_artifacts_show_recovery_command(
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
    demo_database: Path,
    demo_artifact_dir: Path,
) -> None:
    current = demo_artifact_dir / "model/current"
    if failure == "invalid-report":
        report_path = current / "model_report.json"
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        payload["confusion_matrix"] = [[1, 2, 3]]
        report_path.write_text(json.dumps(payload), encoding="utf-8")
    elif failure == "invalid-model":
        joblib.dump({"feature_names_in_": ["wrong"]}, current / "churn_model.joblib")
    else:
        joblib.dump(BrokenPredictor(), current / "churn_model.joblib")

    app = _open_app(monkeypatch, demo_database, demo_artifact_dir)
    app.selectbox[0].set_value("AAA")
    app.radio[0].set_value("Риск ухода").run(timeout=20)

    assert not app.exception
    assert TRAIN_COMMAND in _visible_text(app)


def test_stale_warehouse_shows_exact_recovery_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stale_database = tmp_path / "stale.duckdb"
    with duckdb.connect(str(stale_database)) as connection:
        connection.execute(
            "CREATE TABLE student_course (code_module VARCHAR, code_presentation VARCHAR)"
        )

    app = _open_app(monkeypatch, stale_database)

    assert not app.exception
    assert BUILD_COMMAND in _visible_text(app)
