# CoursePulse Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Создать воспроизводимый сервис продуктовой аналитики для OULAD с SQL-метриками, прогнозом ухода, публичным Streamlit-интерфейсом и техническим README на русском языке.

**Architecture:** Python загружает и проверяет OULAD, затем строит аналитические витрины в DuckDB. SQL-модуль рассчитывает воронку, удержание и сегменты, `scikit-learn` обучает логистическую регрессию на первых 14 днях, а Streamlit читает только подготовленные артефакты. CLI связывает этапы в воспроизводимый пайплайн.

**Tech Stack:** Python 3.11, uv, DuckDB, Pandera, pandas, scikit-learn, Streamlit, Plotly, Typer, pytest, Ruff, mypy, GitHub Actions.

## Global Constraints

- Основная гранулярность: `id_student + code_module + code_presentation`.
- Активация: хотя бы одно действие в VLE и первое оцениваемое задание в первые 14 дней курса.
- Регулярное обучение: активность минимум в трёх учебных неделях.
- Завершение: `Pass` или `Distinction`.
- Уход: `Withdrawn` или отсутствующий итог.
- Процентные сравнения скрываются для сегментов меньше 30 студентов.
- Модель использует только признаки, доступные к концу 14-го дня.
- Проверка модели выполняется на следующем по времени потоке.
- Публичное демо не показывает `id_student`.
- Корреляции не описываются как причинные эффекты.
- README содержит только результаты, полученные проверенными командами проекта.
- Публичное дерево не содержит секретов, переписок, промптов, локальных абсолютных путей и служебных документов.

---

## File Map

```text
.
├── .github/workflows/ci.yml
├── .gitignore
├── .streamlit/config.toml
├── LICENSE
├── README.md
├── pyproject.toml
├── uv.lock
├── assets/
│   └── dashboard.png
├── data/
│   └── demo/
│       ├── assessments.csv
│       ├── courses.csv
│       ├── studentAssessment.csv
│       ├── studentInfo.csv
│       ├── studentRegistration.csv
│       ├── studentVle.csv
│       └── vle.csv
├── docs/
│   ├── data-dictionary.md
│   └── methodology.md
├── scripts/
│   ├── check_public_repo.py
│   └── capture_dashboard.py
├── src/coursepulse/
│   ├── __init__.py
│   ├── app.py
│   ├── cli.py
│   ├── config.py
│   ├── data/
│   │   ├── download.py
│   │   └── validate.py
│   ├── insights/
│   │   └── narrative.py
│   ├── metrics/
│   │   ├── funnel.py
│   │   ├── retention.py
│   │   └── segments.py
│   ├── modeling/
│   │   ├── features.py
│   │   └── train.py
│   ├── sql/
│   │   ├── build_student_course.sql
│   │   ├── build_weekly_activity.sql
│   │   ├── funnel.sql
│   │   ├── retention.sql
│   │   └── segments.sql
│   └── warehouse/
│       └── build.py
└── tests/
    ├── conftest.py
    ├── test_cli.py
    ├── test_data_download.py
    ├── test_data_validate.py
    ├── test_insights.py
    ├── test_metrics.py
    ├── test_modeling.py
    ├── test_public_repo.py
    ├── test_smoke_app.py
    └── test_warehouse.py
```

## Task 1: Project foundation and typed configuration

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `LICENSE`
- Create: `src/coursepulse/__init__.py`
- Create: `src/coursepulse/config.py`
- Create: `src/coursepulse/cli.py`
- Create: `tests/test_cli.py`

**Interfaces:**
- Produces: `Settings.from_env() -> Settings`
- Produces: Typer application `coursepulse.cli:app`
- Produces: CLI command `coursepulse doctor`

- [ ] **Step 1: Write the failing CLI test**

```python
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
```

- [ ] **Step 2: Run the test and verify the import fails**

Run: `uv run pytest tests/test_cli.py -v`

Expected: FAIL because the package and environment do not exist yet.

- [ ] **Step 3: Add project metadata and dependencies**

Create `pyproject.toml` with:

```toml
[project]
name = "coursepulse"
version = "0.1.0"
description = "Сервис продуктовой аналитики для открытых данных OULAD"
readme = "README.md"
requires-python = ">=3.11,<3.13"
license = { text = "MIT" }
dependencies = [
  "duckdb>=1.3,<2",
  "joblib>=1.4,<2",
  "pandas>=2.2,<3",
  "pandera[pandas]>=0.24,<1",
  "plotly>=6,<7",
  "requests>=2.32,<3",
  "scikit-learn>=1.7,<2",
  "streamlit>=1.46,<2",
  "typer>=0.16,<1",
]

[project.optional-dependencies]
dev = [
  "mypy>=1.16,<2",
  "pandas-stubs>=2.2,<3",
  "pytest>=8.4,<9",
  "pytest-cov>=6.2,<7",
  "ruff>=0.12,<1",
]

[project.scripts]
coursepulse = "coursepulse.cli:app"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q --strict-markers"

[tool.ruff]
target-version = "py311"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP", "SIM"]

[tool.mypy]
python_version = "3.11"
strict = true
packages = ["coursepulse"]
```

Create `.gitignore` with `.venv/`, `.env`, `.DS_Store`, `.pytest_cache/`,
`.ruff_cache/`, `.mypy_cache/`, `__pycache__/`, `data/raw/`, `artifacts/`,
`*.duckdb`, `*.joblib`, and Streamlit secrets.

Use the MIT license text in `LICENSE`.

- [ ] **Step 4: Implement settings and the doctor command**

```python
# src/coursepulse/config.py
from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    artifact_dir: Path
    demo_dir: Path

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            data_dir=Path(os.getenv("COURSEPULSE_DATA_DIR", "data/raw")),
            artifact_dir=Path(os.getenv("COURSEPULSE_ARTIFACT_DIR", "artifacts")),
            demo_dir=Path(os.getenv("COURSEPULSE_DEMO_DIR", "data/demo")),
        )
```

```python
# src/coursepulse/cli.py
import platform
import typer

from coursepulse.config import Settings

app = typer.Typer(no_args_is_help=True)


@app.command()
def doctor() -> None:
    settings = Settings.from_env()
    typer.echo("Python 3.11+")
    typer.echo(f"Runtime: {platform.python_version()}")
    typer.echo(f"Data: {settings.data_dir}")
    typer.echo(f"Artifacts: {settings.artifact_dir}")
```

- [ ] **Step 5: Sync, lock and verify**

Run:

```bash
uv sync --extra dev
uv run pytest tests/test_cli.py -v
uv run ruff check .
uv run mypy src
```

Expected: all commands pass and `uv.lock` is created.

- [ ] **Step 6: Commit the foundation**

```bash
git add pyproject.toml uv.lock .gitignore LICENSE src/coursepulse tests/test_cli.py
git commit -m "chore: initialize CoursePulse package"
```

## Task 2: Reproducible demo data and source validation

**Files:**
- Create: `src/coursepulse/data/download.py`
- Create: `src/coursepulse/data/validate.py`
- Create: `data/demo/*.csv`
- Create: `tests/conftest.py`
- Create: `tests/test_data_download.py`
- Create: `tests/test_data_validate.py`
- Modify: `src/coursepulse/cli.py`

**Interfaces:**
- Produces: `download_dataset(destination: Path, url: str, sha256: str) -> Path`
- Produces: `validate_oulad(data_dir: Path) -> ValidationReport`
- Produces: `ValidationReport(files: int, rows: dict[str, int])`
- Produces: CLI command `coursepulse data download`

- [ ] **Step 1: Write failing checksum and schema tests**

```python
from pathlib import Path

import pytest

from coursepulse.data.download import ChecksumError, verify_sha256
from coursepulse.data.validate import DataValidationError, validate_oulad


def test_verify_sha256_rejects_changed_file(tmp_path: Path):
    archive = tmp_path / "oulad.zip"
    archive.write_bytes(b"changed")

    with pytest.raises(ChecksumError, match="SHA-256"):
        verify_sha256(archive, "0" * 64)


def test_validate_oulad_reports_missing_column(demo_data_dir: Path):
    student_info = demo_data_dir / "studentInfo.csv"
    frame = __import__("pandas").read_csv(student_info).drop(columns=["final_result"])
    frame.to_csv(student_info, index=False)

    with pytest.raises(DataValidationError, match="studentInfo.csv.*final_result"):
        validate_oulad(demo_data_dir)
```

- [ ] **Step 2: Run tests and verify both fail**

Run: `uv run pytest tests/test_data_download.py tests/test_data_validate.py -v`

Expected: FAIL because both modules are missing.

- [ ] **Step 3: Create the relational demo fixture**

Create deterministic CSV rows for two modules, two presentations and at least
40 students per presentation. Include all final results, activity before and
after day 14, a late assessment, one missing final result, and segment sizes
both below and above 30. Generate the rows once in `tests/conftest.py` and write
the same fixed fixture to `data/demo/`.

The fixture must use the original OULAD column names from:

```python
REQUIRED_COLUMNS = {
    "courses.csv": {"code_module", "code_presentation", "module_presentation_length"},
    "assessments.csv": {
        "code_module", "code_presentation", "id_assessment",
        "assessment_type", "date", "weight",
    },
    "studentAssessment.csv": {
        "id_assessment", "id_student", "date_submitted", "is_banked", "score",
    },
    "studentInfo.csv": {
        "code_module", "code_presentation", "id_student", "gender", "region",
        "highest_education", "imd_band", "age_band", "num_of_prev_attempts",
        "studied_credits", "disability", "final_result",
    },
    "studentRegistration.csv": {
        "code_module", "code_presentation", "id_student",
        "date_registration", "date_unregistration",
    },
    "studentVle.csv": {
        "code_module", "code_presentation", "id_student", "id_site", "date", "sum_click",
    },
    "vle.csv": {
        "id_site", "code_module", "code_presentation", "activity_type", "week_from", "week_to",
    },
}
```

- [ ] **Step 4: Implement checksum and validation**

`verify_sha256` streams the archive in 1 MB chunks and raises `ChecksumError`
with the expected and actual digest. `validate_oulad` verifies files, columns,
duplicate student-course-presentation rows, nonnegative VLE dates used in the
14-day window, and returns row counts.

Use explicit exceptions:

```python
class DownloadError(RuntimeError): ...
class ChecksumError(DownloadError): ...
class DataValidationError(ValueError): ...


@dataclass(frozen=True)
class ValidationReport:
    files: int
    rows: dict[str, int]
```

- [ ] **Step 5: Implement safe download and CLI**

`download_dataset` downloads into a temporary file inside `destination`,
verifies its digest, extracts into a temporary directory, validates the
extracted files, then atomically replaces `destination`. Never leave a partial
dataset at the final path.

Add Typer sub-app `data` with:

```python
@data_app.command("download")
def download_command(
    url: str = OULAD_URL,
    sha256: str = OULAD_SHA256,
) -> None:
    ...
```

Store the verified source as module constants:

```python
OULAD_URL = "https://schools.stem.open.ac.uk/cdn/files/anonymisedData.zip"
OULAD_SHA256 = "90dda45037939953f979072fa70a809ebe07e90ec783c408762af7698a3825ec"
```

The verified archive size on 2026-07-26 is 46,750,706 bytes. Keep the checksum
check mandatory so an upstream replacement fails visibly instead of silently
changing the analysis.

- [ ] **Step 6: Verify data behavior**

Run:

```bash
uv run pytest tests/test_data_download.py tests/test_data_validate.py -v
uv run coursepulse data validate --source data/demo
```

Expected: tests pass and CLI prints seven validated files with row counts.

- [ ] **Step 7: Commit data ingestion**

```bash
git add src/coursepulse/data src/coursepulse/cli.py data/demo tests
git commit -m "feat: add validated OULAD ingestion"
```

## Task 3: DuckDB analytical warehouse

**Files:**
- Create: `src/coursepulse/warehouse/build.py`
- Create: `src/coursepulse/sql/build_student_course.sql`
- Create: `src/coursepulse/sql/build_weekly_activity.sql`
- Create: `tests/test_warehouse.py`
- Modify: `src/coursepulse/cli.py`

**Interfaces:**
- Consumes: `validate_oulad(data_dir: Path) -> ValidationReport`
- Produces: `build_warehouse(data_dir: Path, database_path: Path) -> BuildReport`
- Produces: tables `student_course`, `weekly_activity`, and raw OULAD views
- Produces: CLI command `coursepulse warehouse build`

- [ ] **Step 1: Write failing warehouse contract tests**

```python
import duckdb

from coursepulse.warehouse.build import build_warehouse


def test_student_course_has_unique_grain(demo_data_dir, tmp_path):
    database = tmp_path / "coursepulse.duckdb"
    report = build_warehouse(demo_data_dir, database)

    with duckdb.connect(str(database), read_only=True) as connection:
        duplicates = connection.sql("""
            SELECT COUNT(*) - COUNT(DISTINCT
                code_module || ':' || code_presentation || ':' || id_student
            ) FROM student_course
        """).fetchone()[0]

    assert report.student_courses > 0
    assert duplicates == 0


def test_day_14_features_ignore_late_activity(demo_data_dir, tmp_path):
    database = tmp_path / "coursepulse.duckdb"
    build_warehouse(demo_data_dir, database)

    with duckdb.connect(str(database), read_only=True) as connection:
        row = connection.sql("""
            SELECT clicks_14d, clicks_total
            FROM student_course
            WHERE id_student = 10001
        """).fetchone()

    assert row[0] < row[1]
```

- [ ] **Step 2: Run tests and verify failure**

Run: `uv run pytest tests/test_warehouse.py -v`

Expected: FAIL because `build_warehouse` does not exist.

- [ ] **Step 3: Implement SQL vitrine**

`build_student_course.sql` must:

- join registration and student information at the required grain;
- aggregate VLE activity for days `0..13` into `clicks_14d`,
  `active_days_14d`, and `content_types_14d`;
- retain `clicks_total` only for descriptive analysis, never modeling;
- detect the earliest assessment by assessment date;
- set `submitted_first_assessment_14d`;
- calculate `early_average_score` only from submissions dated `0..13`;
- set `activated`, `completed`, `churned`, and `regular_learner`;
- preserve segment columns with `"Unknown"` for missing categories.

`build_weekly_activity.sql` must calculate:

```sql
FLOOR((sv.date - first_activity_date) / 7)::INTEGER AS cohort_week
```

and aggregate clicks by student and cohort week.

- [ ] **Step 4: Implement transactional builder**

```python
@dataclass(frozen=True)
class BuildReport:
    student_courses: int
    weekly_rows: int
    database_path: Path


def build_warehouse(data_dir: Path, database_path: Path) -> BuildReport:
    validate_oulad(data_dir)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(database_path)) as connection:
        connection.execute("BEGIN")
        try:
            _create_raw_views(connection, data_dir)
            _run_sql_file(connection, "build_student_course.sql")
            _run_sql_file(connection, "build_weekly_activity.sql")
            _assert_unique_grain(connection)
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
    ...
```

Resolve SQL resources through `importlib.resources`, not the current working
directory.

- [ ] **Step 5: Add CLI and verify**

Add `warehouse build` with `--source` and `--output`. Default to the configured
raw data and `artifacts/coursepulse.duckdb`.

Run:

```bash
uv run pytest tests/test_warehouse.py -v
uv run coursepulse warehouse build --source data/demo
```

Expected: tests pass and the CLI prints student and weekly row counts.

- [ ] **Step 6: Commit the warehouse**

```bash
git add src/coursepulse/warehouse src/coursepulse/sql src/coursepulse/cli.py tests/test_warehouse.py
git commit -m "feat: build DuckDB analytics warehouse"
```

## Task 4: SQL product metrics

**Files:**
- Create: `src/coursepulse/metrics/funnel.py`
- Create: `src/coursepulse/metrics/retention.py`
- Create: `src/coursepulse/metrics/segments.py`
- Create: `src/coursepulse/sql/funnel.sql`
- Create: `src/coursepulse/sql/retention.sql`
- Create: `src/coursepulse/sql/segments.sql`
- Create: `tests/test_metrics.py`

**Interfaces:**
- Produces: `get_funnel(connection, filters: CourseFilter) -> pd.DataFrame`
- Produces: `get_retention(connection, filters: CourseFilter) -> pd.DataFrame`
- Produces: `get_segments(connection, dimension: SegmentDimension, filters: CourseFilter) -> pd.DataFrame`
- Produces: `CourseFilter(module: str | None, presentation: str | None)`

- [ ] **Step 1: Write failing metric tests**

```python
def test_funnel_is_monotonic(metric_connection):
    result = get_funnel(metric_connection, CourseFilter())

    assert result["students"].is_monotonic_decreasing
    assert list(result["step"]) == [
        "registered", "vle_started", "first_assessment",
        "activated", "regular_learning", "completed",
    ]
    assert result.loc[0, "conversion_from_previous"] == 1.0


def test_retention_uses_week_zero_cohort_size(metric_connection):
    result = get_retention(metric_connection, CourseFilter())
    cohort = result[result["cohort_start"] == result["cohort_start"].min()]

    assert cohort["cohort_size"].nunique() == 1
    assert cohort.loc[cohort["week"] == 0, "retention"].iloc[0] == 1.0


def test_small_segment_is_suppressed(metric_connection):
    result = get_segments(metric_connection, "region", CourseFilter())
    small = result[result["students"] < 30]

    assert small["completion_rate"].isna().all()
    assert small["suppressed"].all()
```

- [ ] **Step 2: Run tests and verify failure**

Run: `uv run pytest tests/test_metrics.py -v`

Expected: FAIL because the metrics package does not exist.

- [ ] **Step 3: Implement safe filters**

Create immutable filter and dimension types:

```python
@dataclass(frozen=True)
class CourseFilter:
    module: str | None = None
    presentation: str | None = None


SegmentDimension = Literal[
    "age_band", "region", "highest_education",
    "disability", "num_of_prev_attempts",
]
```

Build filter predicates with positional DuckDB parameters. Do not interpolate
filter values or dimension names into SQL. Map allowed dimensions to fixed SQL
identifiers in Python.

- [ ] **Step 4: Implement metric SQL**

`funnel.sql` returns `step`, `position`, and `students`. Python adds:

```python
result["conversion_from_previous"] = (
    result["students"] / result["students"].shift(1)
).fillna(1.0)
result["lost_from_previous"] = (
    result["students"].shift(1) - result["students"]
).fillna(0).astype(int)
```

`retention.sql` fixes the denominator to the count at week 0 for each cohort.
`segments.sql` returns student count and the three outcome rates. Python sets
rates to `pd.NA` and `suppressed=True` where `students < 30`.

- [ ] **Step 5: Verify metric contracts**

Run:

```bash
uv run pytest tests/test_metrics.py -v
uv run ruff check src/coursepulse/metrics tests/test_metrics.py
uv run mypy src/coursepulse/metrics
```

Expected: all commands pass.

- [ ] **Step 6: Commit metrics**

```bash
git add src/coursepulse/metrics src/coursepulse/sql tests/test_metrics.py
git commit -m "feat: calculate funnel retention and segments"
```

## Task 5: Leakage-safe churn model

**Files:**
- Create: `src/coursepulse/modeling/features.py`
- Create: `src/coursepulse/modeling/train.py`
- Create: `tests/test_modeling.py`
- Modify: `src/coursepulse/cli.py`

**Interfaces:**
- Produces: `load_model_frame(connection) -> pd.DataFrame`
- Produces: `split_by_presentation(frame: pd.DataFrame) -> TemporalSplit`
- Produces: `train_churn_model(frame: pd.DataFrame) -> ModelReport`
- Produces: artifacts `churn_model.joblib` and `model_report.json`
- Produces: CLI command `coursepulse model train`

- [ ] **Step 1: Write failing leakage and temporal split tests**

```python
from coursepulse.modeling.features import FEATURE_COLUMNS, split_by_presentation


def test_feature_contract_excludes_future_columns():
    forbidden = {
        "date_unregistration", "final_result", "clicks_total",
        "weeks_active", "completed", "churned",
    }
    assert forbidden.isdisjoint(FEATURE_COLUMNS)


def test_split_holds_out_latest_presentation(model_frame):
    split = split_by_presentation(model_frame)

    assert set(split.train["code_presentation"]) == {"2013J"}
    assert set(split.test["code_presentation"]) == {"2014J"}
    assert set(split.train.index).isdisjoint(split.test.index)
```

- [ ] **Step 2: Run tests and verify failure**

Run: `uv run pytest tests/test_modeling.py -v`

Expected: FAIL because modeling modules do not exist.

- [ ] **Step 3: Define the model contract**

```python
FEATURE_COLUMNS = [
    "clicks_14d",
    "active_days_14d",
    "content_types_14d",
    "submitted_first_assessment_14d",
    "early_average_score",
    "num_of_prev_attempts",
    "studied_credits",
    "age_band",
    "highest_education",
    "imd_band",
    "disability",
]


@dataclass(frozen=True)
class TemporalSplit:
    train: pd.DataFrame
    test: pd.DataFrame
    train_presentations: tuple[str, ...]
    test_presentation: str
```

Sort presentations by the numeric year and suffix, then hold out the latest
presentation. Raise `InsufficientPresentationsError` when fewer than two are
available.

- [ ] **Step 4: Write the model evaluation test**

```python
def test_model_report_contains_baseline_and_confusion_matrix(model_frame):
    report = train_churn_model(model_frame)

    assert 0.0 <= report.roc_auc <= 1.0
    assert 0.0 <= report.precision <= 1.0
    assert 0.0 <= report.recall <= 1.0
    assert len(report.confusion_matrix) == 2
    assert report.baseline_strategy == "most_frequent"
    assert report.threshold == 0.5
```

- [ ] **Step 5: Implement preprocessing, training and reporting**

Use:

```python
numeric_features = [
    "clicks_14d", "active_days_14d", "content_types_14d",
    "early_average_score", "num_of_prev_attempts", "studied_credits",
]
categorical_features = [
    "submitted_first_assessment_14d", "age_band", "highest_education",
    "imd_band", "disability",
]

preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), numeric_features),
    ("categorical", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical_features),
])
```

Fit `LogisticRegression(max_iter=1000, class_weight="balanced",
random_state=42)`. Evaluate probabilities at threshold `0.5`. Compare against
`DummyClassifier(strategy="most_frequent")`. Return a frozen `ModelReport`
containing the specified metrics, split labels, class balance and the ten
largest absolute coefficients.

```python
@dataclass(frozen=True)
class Coefficient:
    feature: str
    value: float


@dataclass(frozen=True)
class ModelReport:
    roc_auc: float
    precision: float
    recall: float
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    baseline_strategy: str
    baseline_accuracy: float
    threshold: float
    train_presentations: tuple[str, ...]
    test_presentation: str
    train_rows: int
    test_rows: int
    churn_rate_train: float
    churn_rate_test: float
    coefficients: tuple[Coefficient, ...]
```

- [ ] **Step 6: Save artifacts safely and add CLI**

Write model and report into a temporary artifact directory, then atomically
rename it. JSON must use UTF-8 and stable key ordering.

Run:

```bash
uv run pytest tests/test_modeling.py -v
uv run coursepulse model train --database artifacts/coursepulse.duckdb
```

Expected: tests pass and both model files are created.

- [ ] **Step 7: Commit modeling**

```bash
git add src/coursepulse/modeling src/coursepulse/cli.py tests/test_modeling.py
git commit -m "feat: add temporal churn model"
```

## Task 6: Evidence-based product narratives

**Files:**
- Create: `src/coursepulse/insights/narrative.py`
- Create: `tests/test_insights.py`

**Interfaces:**
- Produces: `funnel_insight(frame: pd.DataFrame) -> Insight`
- Produces: `segment_insight(frame: pd.DataFrame, dimension_label: str) -> Insight`
- Produces: `Insight(observation: str, audience_size: int, limitation: str, hypothesis: str)`

- [ ] **Step 1: Write failing narrative tests**

```python
def test_funnel_insight_uses_measured_loss():
    funnel = pd.DataFrame({
        "step": ["registered", "vle_started", "first_assessment"],
        "students": [100, 82, 55],
        "lost_from_previous": [0, 18, 27],
    })

    insight = funnel_insight(funnel)

    assert "27" in insight.observation
    assert insight.audience_size == 27
    assert "не доказывает причину" in insight.limitation
    assert "первого задания" in insight.hypothesis


def test_empty_segment_returns_honest_message():
    insight = segment_insight(pd.DataFrame(), "регион")

    assert insight.audience_size == 0
    assert "недостаточно данных" in insight.observation.lower()
```

- [ ] **Step 2: Run tests and verify failure**

Run: `uv run pytest tests/test_insights.py -v`

Expected: FAIL because the narrative module does not exist.

- [ ] **Step 3: Implement deterministic narratives**

Use templates selected only from measured conditions. Do not call an LLM and do
not infer causality. The largest absolute funnel loss determines the funnel
observation. The segment insight compares only nonsuppressed segments and
reports both group sizes.

```python
@dataclass(frozen=True)
class Insight:
    observation: str
    audience_size: int
    limitation: str
    hypothesis: str
```

If no reliable comparison exists, return an explicit insufficient-data
message and a hypothesis to collect more observations.

- [ ] **Step 4: Verify narratives**

Run:

```bash
uv run pytest tests/test_insights.py -v
uv run ruff check src/coursepulse/insights tests/test_insights.py
```

Expected: all checks pass.

- [ ] **Step 5: Commit narratives**

```bash
git add src/coursepulse/insights tests/test_insights.py
git commit -m "feat: generate evidence-based product insights"
```

## Task 7: Streamlit analytical interface

**Files:**
- Create: `src/coursepulse/app.py`
- Create: `.streamlit/config.toml`
- Create: `tests/test_smoke_app.py`

**Interfaces:**
- Consumes: DuckDB tables, metric functions, model report and insight functions
- Produces: five Streamlit pages selected through top navigation
- Produces: cached `open_database(path: Path) -> duckdb.DuckDBPyConnection`

- [ ] **Step 1: Write the failing smoke test**

```python
from streamlit.testing.v1 import AppTest


def test_demo_app_renders_without_exception(monkeypatch, demo_database):
    monkeypatch.setenv("COURSEPULSE_DATABASE", str(demo_database))
    app = AppTest.from_file("src/coursepulse/app.py")
    app.run(timeout=20)

    assert not app.exception
    assert app.title[0].value == "CoursePulse"
    assert any("Воронка" in item.value for item in app.radio)
```

- [ ] **Step 2: Run the smoke test and verify failure**

Run: `uv run pytest tests/test_smoke_app.py -v`

Expected: FAIL because the app does not exist.

- [ ] **Step 3: Establish the visual system**

Use a light editorial dashboard:

- background `#F5F7F4`;
- surface `#FFFFFF`;
- text `#17211B`;
- muted text `#68736C`;
- primary `#176B45`;
- warning `#C9702B`;
- danger `#B84236`;
- 8 px spacing grid;
- 12 px card radius;
- maximum content width 1280 px;
- no gradients, glass effects, decorative emojis or stock illustrations;
- Plotly charts use the same semantic colors and readable direct labels;
- every interactive control has a visible label;
- charts remain legible at 360 px and 1280 px widths.

Set Streamlit theme values in `.streamlit/config.toml`. Add minimal scoped CSS
for layout and typography only. Do not replace native buttons or controls with
HTML.

- [ ] **Step 4: Implement navigation and filters**

Use `st.navigation` or a horizontal radio with these exact labels:

```python
PAGES = ["Обзор", "Воронка", "Удержание", "Сегменты", "Риск ухода"]
```

Filters for course and presentation live in the sidebar and are populated from
`student_course`. An unavailable database renders `st.error` with the exact
build command and calls `st.stop()`.

- [ ] **Step 5: Implement analytical pages**

Render:

- Overview: four KPI cards, worst funnel transition and one verified insight.
- Funnel: horizontal funnel bars, step conversion and absolute loss table.
- Retention: cohort heatmap and cohort curves.
- Segments: dimension selector, outcome bars, sample size and suppression note.
- Churn: ROC-AUC, precision, recall, confusion matrix, baseline comparison,
  coefficient chart and score distribution.

Each page ends with the four fields from `Insight`. Do not show student IDs.

- [ ] **Step 6: Verify interface behavior**

Run:

```bash
uv run pytest tests/test_smoke_app.py -v
uv run streamlit run src/coursepulse/app.py --server.headless true
```

Use a browser at 360 x 800 and 1440 x 1000. Verify no horizontal overflow,
truncated labels, overlapping charts or empty unexplained panels. Check keyboard
focus and text contrast.

- [ ] **Step 7: Commit the interface**

```bash
git add src/coursepulse/app.py .streamlit/config.toml tests/test_smoke_app.py
git commit -m "feat: add Streamlit analytics dashboard"
```

## Task 8: Technical documentation and verified screenshot

**Files:**
- Create: `README.md`
- Create: `docs/data-dictionary.md`
- Create: `docs/methodology.md`
- Create: `scripts/capture_dashboard.py`
- Create: `assets/dashboard.png`
- Modify: `pyproject.toml`

**Interfaces:**
- Consumes: working CLI, app, verified metrics and model report
- Produces: public Russian README and 1440 x 1000 PNG screenshot

- [ ] **Step 1: Add a screenshot capture script**

Use Playwright as a development dependency. The script opens the running
Streamlit application, waits for the title and chart containers, disables
animation through injected CSS, and captures `assets/dashboard.png` at
1440 x 1000.

```python
with sync_playwright() as playwright:
    browser = playwright.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    page.goto("http://127.0.0.1:8501", wait_until="networkidle")
    page.get_by_text("CoursePulse", exact=True).wait_for()
    page.screenshot(path="assets/dashboard.png", full_page=True)
    browser.close()
```

- [ ] **Step 2: Generate and inspect verified outputs**

Run:

```bash
uv run coursepulse warehouse build --source data/demo
uv run coursepulse model train
uv run streamlit run src/coursepulse/app.py --server.headless true
uv run python scripts/capture_dashboard.py
```

Inspect the PNG at final size. Record only metrics returned by
`artifacts/model_report.json` and SQL queries against the generated database.

- [ ] **Step 3: Write the technical README**

Use this exact section order:

```markdown
# CoursePulse

Короткое описание задачи и результата.

[Скриншот]

[Демо] · [Локальный запуск] · [Методология]

## Архитектура
## Почему такой стек
## Модель данных
## Как считаются метрики
## Прогноз ухода
## Проверенные результаты
## Продуктовые гипотезы
## Тестирование
## Ограничения
## Локальный запуск
## Структура проекта
## Источник данных и лицензия
```

The architecture diagram uses Mermaid and the real module names. Include one
short funnel SQL excerpt and one retention excerpt copied from committed SQL.
Explain the temporal holdout and forbidden future columns. Put commands from
the specification verbatim and verify them in a clean environment.

Do not insert a live demo URL until deployment exists. Use no placeholder link.

- [ ] **Step 4: Add methodology and data dictionary**

`docs/methodology.md` defines funnel steps, cohort denominator, suppression
threshold, target, feature window, temporal split and limitations.

`docs/data-dictionary.md` documents every column in `student_course` and
`weekly_activity`, including type, source and whether the field is allowed in
modeling.

- [ ] **Step 5: Verify documentation**

Run:

```bash
uv run python -m pip check
uv run pytest -q
uv run ruff check .
uv run mypy src
```

Manually run every command copied into README in a temporary clean directory.
Open README rendering and confirm the Mermaid diagram, image, anchors and local
links resolve.

- [ ] **Step 6: Commit documentation**

```bash
git add README.md docs/data-dictionary.md docs/methodology.md \
  scripts/capture_dashboard.py assets/dashboard.png pyproject.toml uv.lock
git commit -m "docs: publish verified CoursePulse case study"
```

## Task 9: Public repository guard and continuous integration

**Files:**
- Create: `scripts/check_public_repo.py`
- Create: `tests/test_public_repo.py`
- Create: `.github/workflows/ci.yml`
- Modify: `README.md`
- Delete before public release: `docs/superpowers/`

**Interfaces:**
- Produces: `scan_repository(root: Path) -> list[Finding]`
- Produces: CLI-compatible script returning exit code 1 when findings exist
- Produces: GitHub Actions checks for Python 3.11 and 3.12

- [ ] **Step 1: Write failing public-tree tests**

```python
from scripts.check_public_repo import scan_repository


def test_scanner_finds_prompt_export(tmp_path):
    (tmp_path / "notes.md").write_text("system prompt: secret", encoding="utf-8")

    findings = scan_repository(tmp_path)

    assert any(item.rule == "conversation-artifact" for item in findings)


def test_scanner_ignores_git_and_lockfile(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("internal", encoding="utf-8")
    (tmp_path / "uv.lock").write_text("OpenAI package metadata", encoding="utf-8")

    assert scan_repository(tmp_path) == []
```

- [ ] **Step 2: Run the scanner tests and verify failure**

Run: `uv run pytest tests/test_public_repo.py -v`

Expected: FAIL because the scanner does not exist.

- [ ] **Step 3: Implement bounded repository scanning**

Scan committed text files returned by `git ls-files`, excluding `.git`,
`uv.lock`, binary assets and the scanner's own test fixtures. Rules:

```python
RULES = {
    "conversation-artifact": [
        r"(?i)\bsystem prompt\b",
        r"(?i)\bexported conversation\b",
        r"(?i)\bchatgpt\b",
        r"(?i)\bclaude\b",
    ],
    "local-path": [
        r"/Users/[A-Za-z0-9._-]+/",
        r"/home/[A-Za-z0-9._-]+/",
    ],
    "secret": [
        r"(?i)(api[_-]?key|secret|token)\s*=\s*['\"][^'\"]+",
    ],
    "working-document": [
        r"^docs/superpowers/",
    ],
}
```

Return file, line, rule and a redacted excerpt. Never print a matched secret.

- [ ] **Step 4: Add CI**

Create a matrix for Python 3.11 and 3.12:

```yaml
steps:
  - uses: actions/checkout@v4
  - uses: astral-sh/setup-uv@v6
    with:
      enable-cache: true
  - run: uv python install ${{ matrix.python-version }}
  - run: uv sync --extra dev
  - run: uv run ruff check .
  - run: uv run ruff format --check .
  - run: uv run mypy src
  - run: uv run pytest --cov=coursepulse --cov-report=term-missing
  - run: uv run python scripts/check_public_repo.py
```

Do not add a coverage badge until the first successful CI run provides a real
value.

- [ ] **Step 5: Run the complete release check**

First remove the internal planning directory in a normal commit:

```bash
git rm -r docs/superpowers
git commit -m "chore: remove internal planning documents"
```

Then run:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest --cov=coursepulse --cov-report=term-missing
uv run python scripts/check_public_repo.py
git status --short
```

Expected: every command passes and `git status --short` is empty.

- [ ] **Step 6: Perform final visual and content review**

Open README and the live local application at 360 x 800 and 1440 x 1000.
Confirm:

- screenshot matches the current interface;
- README contains no unsupported metric;
- charts use the metric definitions in methodology;
- no student identifier appears;
- small segments are suppressed;
- app errors contain a recovery command rather than a traceback;
- all internal links work;
- no text claims causality.

- [ ] **Step 7: Commit CI and public guard**

```bash
git add .github/workflows/ci.yml scripts/check_public_repo.py \
  tests/test_public_repo.py README.md
git commit -m "ci: verify tests and public repository hygiene"
```

## Task 10: Deployment handoff

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: clean GitHub repository and verified demo build
- Produces: Streamlit Community Cloud deployment URL

- [ ] **Step 1: Push the repository**

Create a public GitHub repository named `coursepulse` only after confirming the
target GitHub account. Add it as `origin`, then push `main`. Do not force-push
or rewrite the existing history.

- [ ] **Step 2: Verify CI**

Wait for the GitHub Actions workflow. If it fails, inspect the exact log, fix
the cause with a test-first commit, push again and wait for a successful run.

- [ ] **Step 3: Deploy Streamlit**

Create a Streamlit Community Cloud application from `main` with entrypoint
`src/coursepulse/app.py` and Python 3.11. Do not configure secrets because the
demo uses committed sample data.

- [ ] **Step 4: Verify production behavior**

Open the production URL in a clean browser session. Test all five pages, course
and presentation filters, small-segment suppression, model metrics and mobile
layout.

- [ ] **Step 5: Add the verified demo URL**

Insert the production URL into the README only after the deployment passes the
previous step.

Run the public scanner and README link check again, then commit:

```bash
git add README.md
git commit -m "docs: add verified live demo"
git push origin main
```

- [ ] **Step 6: Confirm final acceptance**

Confirm the GitHub repository is public, CI is green, the demo returns HTTP
200, README renders the screenshot and diagram, and the local working tree is
clean.
