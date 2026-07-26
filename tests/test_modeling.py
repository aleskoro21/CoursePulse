import pandas as pd
import pytest


@pytest.fixture
def model_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for presentation in ("2013J", "2014J"):
        for student in range(12):
            rows.append(
                {
                    "code_presentation": presentation,
                    "clicks_14d": student + 1,
                    "active_days_14d": student % 5,
                    "content_types_14d": 1 + (student % 3),
                    "submitted_first_assessment_14d": student % 2 == 0,
                    "early_average_score": 45.0 + student,
                    "num_of_prev_attempts": student % 3,
                    "studied_credits": 60,
                    "age_band": "0-35" if student < 8 else "35-55",
                    "highest_education": "A Level or Equivalent",
                    "imd_band": "20-30%",
                    "disability": "N",
                    "churned": student % 3 == 0,
                }
            )
    return pd.DataFrame(rows)


def test_feature_contract_excludes_future_columns() -> None:
    from coursepulse.modeling.features import FEATURE_COLUMNS

    forbidden = {
        "date_unregistration",
        "final_result",
        "clicks_total",
        "weeks_active",
        "completed",
        "churned",
    }
    assert forbidden.isdisjoint(FEATURE_COLUMNS)


def test_split_holds_out_latest_presentation(model_frame: pd.DataFrame) -> None:
    from coursepulse.modeling.features import split_by_presentation

    split = split_by_presentation(model_frame)

    assert set(split.train["code_presentation"]) == {"2013J"}
    assert set(split.test["code_presentation"]) == {"2014J"}
    assert set(split.train.index).isdisjoint(split.test.index)


def test_model_report_contains_baseline_and_confusion_matrix(model_frame: pd.DataFrame) -> None:
    from coursepulse.modeling.train import train_churn_model

    report = train_churn_model(model_frame)

    assert 0.0 <= report.roc_auc <= 1.0
    assert 0.0 <= report.precision <= 1.0
    assert 0.0 <= report.recall <= 1.0
    assert len(report.confusion_matrix) == 2
    assert report.baseline_strategy == "most_frequent"
    assert report.threshold == 0.5
