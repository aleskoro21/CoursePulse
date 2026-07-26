"""Build the DuckDB tables used by CoursePulse analytics."""

from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import duckdb

from coursepulse.data.validate import REQUIRED_COLUMNS, validate_oulad


@dataclass(frozen=True)
class BuildReport:
    """Counts produced by one successful warehouse build."""

    student_courses: int
    weekly_rows: int
    database_path: Path


_RAW_VIEW_NAMES = {
    "courses.csv": "raw_courses",
    "assessments.csv": "raw_assessments",
    "studentAssessment.csv": "raw_student_assessment",
    "studentInfo.csv": "raw_student_info",
    "studentRegistration.csv": "raw_student_registration",
    "studentVle.csv": "raw_student_vle",
    "vle.csv": "raw_vle",
}


def _create_raw_views(connection: duckdb.DuckDBPyConnection, data_dir: Path) -> None:
    """Expose the validated CSV inputs as stable, queryable DuckDB views."""
    for filename in REQUIRED_COLUMNS:
        view_name = _RAW_VIEW_NAMES[filename]
        source_path = str(data_dir / filename).replace("'", "''")
        connection.execute(
            f"CREATE OR REPLACE VIEW {view_name} AS "
            f"SELECT * FROM read_csv_auto('{source_path}', header = true)"
        )


def _run_sql_file(connection: duckdb.DuckDBPyConnection, filename: str) -> None:
    """Execute a packaged SQL resource without relying on the caller's cwd."""
    statement = resources.files("coursepulse.sql").joinpath(filename).read_text(encoding="utf-8")
    connection.execute(statement)


def _assert_unique_grain(connection: duckdb.DuckDBPyConnection) -> None:
    duplicate_groups = connection.execute(
        """
        SELECT COUNT(*)
        FROM (
            SELECT code_module, code_presentation, id_student
            FROM student_course
            GROUP BY code_module, code_presentation, id_student
            HAVING COUNT(*) > 1
        )
        """
    ).fetchone()
    if duplicate_groups is None or duplicate_groups[0] != 0:
        raise RuntimeError("student_course violates the student-course-presentation grain")


def build_warehouse(data_dir: Path, database_path: Path) -> BuildReport:
    """Validate OULAD source files and atomically rebuild analytical tables."""
    source = Path(data_dir)
    database = Path(database_path)
    validate_oulad(source)
    database.parent.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(str(database)) as connection:
        connection.execute("BEGIN")
        try:
            _create_raw_views(connection, source)
            _run_sql_file(connection, "build_student_course.sql")
            _run_sql_file(connection, "build_weekly_activity.sql")
            _assert_unique_grain(connection)
            student_course_count = connection.execute(
                "SELECT COUNT(*) FROM student_course"
            ).fetchone()
            weekly_activity_count = connection.execute(
                "SELECT COUNT(*) FROM weekly_activity"
            ).fetchone()
            if student_course_count is None or weekly_activity_count is None:
                raise RuntimeError("Warehouse tables did not return row counts")
            student_courses = student_course_count[0]
            weekly_rows = weekly_activity_count[0]
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise

    return BuildReport(
        student_courses=int(student_courses),
        weekly_rows=int(weekly_rows),
        database_path=database,
    )
