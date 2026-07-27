import duckdb
import pandas as pd
import pytest

from coursepulse.warehouse.build import build_warehouse


@pytest.fixture
def metric_connection(demo_data_dir, tmp_path):
    database = tmp_path / "coursepulse.duckdb"
    build_warehouse(demo_data_dir, database)
    connection = duckdb.connect(str(database), read_only=True)
    try:
        yield connection
    finally:
        connection.close()


def test_funnel_is_monotonic(metric_connection) -> None:
    from coursepulse.metrics.funnel import CourseFilter, get_funnel

    result = get_funnel(metric_connection, CourseFilter())

    assert result["students"].is_monotonic_decreasing
    assert list(result["step"]) == [
        "registered",
        "vle_started",
        "first_assessment",
        "activated",
        "regular_learning",
        "completed",
    ]
    assert result.loc[0, "conversion_from_previous"] == 1.0


def test_retention_uses_week_zero_cohort_size(metric_connection) -> None:
    from coursepulse.metrics.funnel import CourseFilter
    from coursepulse.metrics.retention import get_retention

    result = get_retention(metric_connection, CourseFilter())
    cohort = result[result["cohort_start"] == result["cohort_start"].min()]

    assert cohort["cohort_size"].nunique() == 1
    assert cohort.loc[cohort["week"] == 0, "retention"].iloc[0] == 1.0


def test_retention_includes_zero_weeks_and_keeps_course_cohorts_separate(
    metric_connection,
) -> None:
    from coursepulse.metrics.funnel import CourseFilter
    from coursepulse.metrics.retention import get_retention

    result = get_retention(metric_connection, CourseFilter())

    assert result.groupby(["code_module", "code_presentation"])["week"].max().to_dict() == {
        ("AAA", "2013J"): 37,
        ("BBB", "2014J"): 36,
    }
    assert result.loc[result["week"] == 1, "retained_students"].eq(0).all()
    assert result.loc[result["week"] > 2, "retained_students"].eq(0).all()
    assert result.groupby(["code_module", "code_presentation", "cohort_start"]).ngroups == 2


def test_retention_horizon_uses_exact_first_activity_date(demo_data_dir, tmp_path) -> None:
    courses_path = demo_data_dir / "courses.csv"
    courses = pd.read_csv(courses_path)
    courses.loc[courses["code_module"] == "AAA", "module_presentation_length"] = 10
    courses.to_csv(courses_path, index=False)

    activity_path = demo_data_dir / "studentVle.csv"
    activity = pd.read_csv(activity_path)
    aaa = activity["code_module"] == "AAA"
    activity.loc[aaa & (activity["date"] == 7), "date"] = 6
    activity.to_csv(activity_path, index=False)

    database = tmp_path / "coursepulse.duckdb"
    build_warehouse(demo_data_dir, database)
    with duckdb.connect(str(database), read_only=True) as connection:
        from coursepulse.metrics.funnel import CourseFilter
        from coursepulse.metrics.retention import get_retention

        result = get_retention(connection, CourseFilter(module="AAA"))

    assert result["week"].tolist() == [0]


def test_retention_horizon_requires_opportunity_for_every_cohort_member(
    demo_data_dir, tmp_path
) -> None:
    courses_path = demo_data_dir / "courses.csv"
    courses = pd.read_csv(courses_path)
    courses.loc[courses["code_module"] == "AAA", "module_presentation_length"] = 10
    courses.to_csv(courses_path, index=False)

    activity_path = demo_data_dir / "studentVle.csv"
    activity = pd.read_csv(activity_path)
    aaa_early = (activity["code_module"] == "AAA") & (activity["date"] == 7)
    activity.loc[aaa_early, "date"] = 6
    activity.loc[
        (activity["code_module"] == "AAA")
        & (activity["id_student"] == 10000)
        & (activity["date"] == 6),
        "date",
    ] = 0
    activity.to_csv(activity_path, index=False)

    database = tmp_path / "coursepulse.duckdb"
    build_warehouse(demo_data_dir, database)
    with duckdb.connect(str(database), read_only=True) as connection:
        from coursepulse.metrics.funnel import CourseFilter
        from coursepulse.metrics.retention import get_retention

        result = get_retention(connection, CourseFilter(module="AAA"))

    assert result["week"].tolist() == [0]
    assert result["retention"].tolist() == [1.0]


def test_retention_insight_preserves_full_cohort_identity() -> None:
    from coursepulse.app import _retention_insight

    frame = pd.DataFrame(
        {
            "code_module": ["AAA", "AAA", "BBB", "BBB"],
            "code_presentation": ["2013J", "2013J", "2014J", "2014J"],
            "cohort_start": [1, 1, 1, 1],
            "week": [0, 3, 0, 2],
            "cohort_size": [10, 10, 20, 20],
            "retained_students": [10, 2, 20, 5],
        }
    )

    insight = _retention_insight(frame)

    assert insight.audience_size == 30
    assert "7 из 30" in insight.observation


def test_small_segment_is_suppressed(metric_connection) -> None:
    from coursepulse.metrics.funnel import CourseFilter
    from coursepulse.metrics.segments import get_segments

    result = get_segments(metric_connection, "region", CourseFilter())
    small = result[result["students"] < 30]

    assert not small.empty
    assert small["completion_rate"].isna().all()
    assert small["suppressed"].all()


def test_dimension_is_limited_to_the_supported_allowlist(metric_connection) -> None:
    from coursepulse.metrics.funnel import CourseFilter
    from coursepulse.metrics.segments import get_segments

    with pytest.raises(ValueError, match="Unsupported segment dimension"):
        get_segments(metric_connection, "region; DROP TABLE student_course", CourseFilter())


def test_metrics_return_empty_outputs_for_unknown_course(metric_connection) -> None:
    from coursepulse.metrics.funnel import CourseFilter, get_funnel
    from coursepulse.metrics.retention import get_retention
    from coursepulse.metrics.segments import get_segments

    filters = CourseFilter(module="UNKNOWN")

    assert get_funnel(metric_connection, filters)["students"].eq(0).all()
    assert get_retention(metric_connection, filters).empty
    assert get_segments(metric_connection, "region", filters).empty
