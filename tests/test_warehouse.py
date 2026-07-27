import duckdb
import pandas as pd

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


def test_feature_windows_and_outcome_flags_follow_metric_definitions(demo_data_dir, tmp_path):
    database = tmp_path / "coursepulse.duckdb"
    build_warehouse(demo_data_dir, database)

    with duckdb.connect(str(database), read_only=True) as connection:
        activated = connection.sql("""
            SELECT
                clicks_14d,
                active_days_14d,
                content_types_14d,
                submitted_first_assessment_14d,
                submitted_first_assessment,
                activated,
                regular_learner,
                completed,
                churned
            FROM student_course
            WHERE id_student = 10000
        """).fetchone()
        withdrawn = connection.sql("""
            SELECT completed, churned
            FROM student_course
            WHERE id_student = 10002
        """).fetchone()
        unknown = connection.sql("""
            SELECT final_result, completed, churned
            FROM student_course
            WHERE id_student = 10139
        """).fetchone()

    assert activated == (2, 1, 1, True, True, True, False, True, False)
    assert withdrawn == (False, True)
    assert unknown == ("Unknown", False, True)


def test_weekly_activity_uses_each_students_first_activity_date(demo_data_dir, tmp_path):
    database = tmp_path / "coursepulse.duckdb"
    build_warehouse(demo_data_dir, database)

    with duckdb.connect(str(database), read_only=True) as connection:
        rows = connection.sql("""
            SELECT first_activity_date, cohort_week, clicks
            FROM weekly_activity
            WHERE id_student = 10000
            ORDER BY cohort_week
        """).fetchall()

    assert rows == [(7, 0, 2), (7, 2, 1)]


def test_first_assignment_is_ever_submitted_but_activation_uses_days_0_to_13(
    demo_data_dir, tmp_path
):
    assessment = demo_data_dir / "studentAssessment.csv"
    frame = pd.read_csv(assessment)
    first_id = frame["id_assessment"].min()
    target = (frame["id_student"] == 10000) & (frame["id_assessment"] == first_id)
    frame.loc[target, "date_submitted"] = 20
    frame.to_csv(assessment, index=False)
    database = tmp_path / "coursepulse.duckdb"
    build_warehouse(demo_data_dir, database)

    with duckdb.connect(str(database), read_only=True) as connection:
        row = connection.execute(
            "SELECT submitted_first_assessment, submitted_first_assessment_14d, activated "
            "FROM student_course WHERE id_student = 10000"
        ).fetchone()

    assert row == (True, False, False)
