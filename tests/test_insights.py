import pandas as pd

from coursepulse.insights.narrative import funnel_insight, segment_insight


def test_funnel_insight_uses_measured_loss() -> None:
    funnel = pd.DataFrame(
        {
            "step": ["registered", "vle_started", "first_assessment"],
            "students": [100, 82, 55],
            "lost_from_previous": [0, 18, 27],
        }
    )

    insight = funnel_insight(funnel)

    assert "27" in insight.observation
    assert insight.audience_size == 27
    assert "не доказывает причину" in insight.limitation
    assert "первого задания" in insight.hypothesis


def test_funnel_insight_returns_insufficient_data_for_empty_frame() -> None:
    insight = funnel_insight(pd.DataFrame())

    assert insight.audience_size == 0
    assert "недостаточно данных" in insight.observation.lower()
    assert "собрать" in insight.hypothesis.lower()


def test_funnel_insight_uses_natural_regular_learning_label() -> None:
    funnel = pd.DataFrame(
        {
            "step": ["activated", "regular_learning"],
            "students": [80, 0],
            "lost_from_previous": [0, 80],
        }
    )

    insight = funnel_insight(funnel)

    assert "Перед этапом «регулярное обучение»" in insight.observation


def test_segment_insight_compares_only_nonsuppressed_segments() -> None:
    segments = pd.DataFrame(
        {
            "region": ["North", "South", "Hidden"],
            "students": [60, 40, 20],
            "completion_rate": [0.75, 0.50, pd.NA],
            "suppressed": [False, False, True],
        }
    )

    insight = segment_insight(segments, "регион")

    assert "North" in insight.observation
    assert "South" in insight.observation
    assert "60" in insight.observation
    assert "40" in insight.observation
    assert "Hidden" not in insight.observation
    assert insight.audience_size == 100
    assert "не доказывает причину" in insight.limitation


def test_segment_insight_reports_no_difference_for_equal_eligible_rates() -> None:
    segments = pd.DataFrame(
        {
            "region": ["North", "South"],
            "students": [60, 40],
            "completion_rate": [0.75, 0.75],
            "suppressed": [False, False],
        }
    )

    insight = segment_insight(segments, "регион")

    assert insight.audience_size == 100
    assert "нет наблюдаемой разницы" in insight.observation.lower()


def test_segment_insight_uses_rate_with_largest_measured_gap() -> None:
    segments = pd.DataFrame(
        {
            "region": ["North", "South"],
            "students": [60, 40],
            "completion_rate": [0.70, 0.60],
            "activation_rate": [0.90, 0.40],
            "churn_rate": [0.20, 0.25],
            "suppressed": [False, False],
        }
    )

    insight = segment_insight(segments, "регион")

    assert "доля активировавшихся" in insight.observation
    assert "90.0%" in insight.observation
    assert "40.0%" in insight.observation


def test_empty_segment_returns_honest_message() -> None:
    insight = segment_insight(pd.DataFrame(), "регион")

    assert insight.audience_size == 0
    assert "недостаточно данных" in insight.observation.lower()
