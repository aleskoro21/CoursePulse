import os
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def model_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for presentation in ("2013J", "2014J"):
        for student in range(12):
            rows.append(
                {
                    "code_module": "AAA",
                    "code_presentation": presentation,
                    "clicks_14d": student + 1,
                    "active_days_14d": student % 5,
                    "content_types_14d": 1 + (student % 3),
                    "submitted_first_assessment_14d": student % 2 == 0,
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
        "early_average_score",
        "score",
    }
    assert forbidden.isdisjoint(FEATURE_COLUMNS)


def test_split_holds_out_latest_presentation(model_frame: pd.DataFrame) -> None:
    from coursepulse.modeling.features import split_by_presentation

    split = split_by_presentation(model_frame)

    assert set(split.train["code_presentation"]) == {"2013J"}
    assert set(split.test["code_presentation"]) == {"2014J"}
    assert set(split.train.index).isdisjoint(split.test.index)


def test_split_orders_same_year_by_suffix(model_frame: pd.DataFrame) -> None:
    from coursepulse.modeling.features import split_by_presentation

    frame = model_frame.copy()
    frame.loc[frame["code_presentation"] == "2014J", "code_presentation"] = "2013B"
    split = split_by_presentation(frame)

    assert split.train_presentations == ("2013B",)
    assert split.test_presentation == "2013J"


def test_split_requires_two_presentations(model_frame: pd.DataFrame) -> None:
    from coursepulse.modeling.features import InsufficientPresentationsError, split_by_presentation

    single_presentation = model_frame.assign(code_presentation="2014J")

    with pytest.raises(InsufficientPresentationsError, match="At least two presentations"):
        split_by_presentation(single_presentation)


def test_model_report_contains_baseline_and_confusion_matrix(model_frame: pd.DataFrame) -> None:
    from coursepulse.modeling.train import fit_churn_model

    model, report = fit_churn_model(model_frame)

    assert report.code_module == "AAA"
    assert model.coursepulse_code_module_ == "AAA"
    assert 0.0 <= report.roc_auc <= 1.0
    assert 0.0 <= report.precision <= 1.0
    assert 0.0 <= report.recall <= 1.0
    assert len(report.confusion_matrix) == 2
    assert report.baseline_strategy == "most_frequent"
    assert report.threshold == 0.5


def test_model_rejects_single_class_training_data(model_frame: pd.DataFrame) -> None:
    from coursepulse.modeling.train import train_churn_model

    frame = model_frame.copy()
    frame.loc[frame["code_presentation"] == "2013J", "churned"] = False

    with pytest.raises(ValueError, match="both churn classes"):
        train_churn_model(frame)


def test_model_rejects_single_class_test_data(model_frame: pd.DataFrame) -> None:
    from coursepulse.modeling.train import train_churn_model

    frame = model_frame.copy()
    frame.loc[frame["code_presentation"] == "2014J", "churned"] = False

    with pytest.raises(ValueError, match="Test presentation must contain both churn classes"):
        train_churn_model(frame)


def test_split_rejects_cross_course_temporal_substitution(model_frame: pd.DataFrame) -> None:
    from coursepulse.modeling.features import InsufficientPresentationsError, split_by_presentation

    frame = model_frame.copy()
    frame.loc[frame["code_presentation"] == "2014J", "code_module"] = "BBB"

    with pytest.raises(InsufficientPresentationsError, match="exactly one course"):
        split_by_presentation(frame)


def test_model_handles_unseen_test_categories(model_frame: pd.DataFrame) -> None:
    from coursepulse.modeling.train import train_churn_model

    frame = model_frame.copy()
    frame.loc[frame["code_presentation"] == "2014J", "age_band"] = "55+"

    report = train_churn_model(frame)

    assert report.test_rows == 12
    assert report.test_presentation == "2014J"


def test_failed_publication_keeps_current_model_pair(
    model_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from coursepulse.modeling import train

    model, report = train.fit_churn_model(model_frame)
    model_path, report_path = train.save_model_artifacts(model, report, tmp_path)
    prior_target = os.readlink(tmp_path / "model" / "current")
    prior_report = report_path.read_text(encoding="utf-8")
    original_replace = train.os.replace

    def fail_current_swap(source: Path | str, destination: Path | str) -> None:
        if Path(destination).name == "current":
            raise OSError("simulated pointer swap failure")
        original_replace(source, destination)

    monkeypatch.setattr(train.os, "replace", fail_current_swap)

    with pytest.raises(OSError, match="simulated pointer swap failure"):
        train.save_model_artifacts(model, replace(report, roc_auc=0.1), tmp_path)

    assert os.readlink(tmp_path / "model" / "current") == prior_target
    assert train.resolve_model_artifacts(tmp_path) == (model_path, report_path)
    assert report_path.read_text(encoding="utf-8") == prior_report
    assert len(list((tmp_path / "model" / ".versions").iterdir())) == 1
