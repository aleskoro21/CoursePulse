from pathlib import Path

import pandas as pd
import pytest

from coursepulse.data.validate import REQUIRED_COLUMNS, DataValidationError, validate_oulad


def test_validate_oulad_reports_missing_column(demo_data_dir: Path) -> None:
    student_info = demo_data_dir / "studentInfo.csv"
    frame = pd.read_csv(student_info).drop(columns=["final_result"])
    frame.to_csv(student_info, index=False)

    with pytest.raises(DataValidationError, match=r"studentInfo.csv.*final_result"):
        validate_oulad(demo_data_dir)


def test_validate_oulad_reports_rows_for_complete_fixture(demo_data_dir: Path) -> None:
    report = validate_oulad(demo_data_dir)

    assert report.files == 7
    assert report.rows["studentInfo.csv"] == 80
    assert report.rows["studentVle.csv"] == 160


def test_validate_oulad_rejects_duplicate_student_course(demo_data_dir: Path) -> None:
    student_info = demo_data_dir / "studentInfo.csv"
    frame = pd.read_csv(student_info)
    pd.concat([frame, frame.iloc[[0]]], ignore_index=True).to_csv(student_info, index=False)

    with pytest.raises(DataValidationError, match="duplicate student-course-presentation"):
        validate_oulad(demo_data_dir)


def test_validate_oulad_requires_nonnegative_vle_activity_in_first_14_days(
    demo_data_dir: Path,
) -> None:
    student_vle = demo_data_dir / "studentVle.csv"
    frame = pd.read_csv(student_vle)
    frame["date"] = -1
    frame.to_csv(student_vle, index=False)

    with pytest.raises(DataValidationError, match=r"studentVle.csv.*0-13"):
        validate_oulad(demo_data_dir)


def test_validate_oulad_rejects_day_14_as_the_only_early_vle_activity(
    demo_data_dir: Path,
) -> None:
    student_vle = demo_data_dir / "studentVle.csv"
    frame = pd.read_csv(student_vle)
    frame["date"] = 14
    frame.to_csv(student_vle, index=False)

    with pytest.raises(DataValidationError, match=r"studentVle.csv.*0-13"):
        validate_oulad(demo_data_dir)


def test_validate_oulad_rejects_unknown_nonempty_final_result(demo_data_dir: Path) -> None:
    student_info = demo_data_dir / "studentInfo.csv"
    frame = pd.read_csv(student_info)
    frame.loc[0, "final_result"] = "Completed"
    frame.to_csv(student_info, index=False)

    with pytest.raises(DataValidationError, match=r"unknown final_result.*Completed"):
        validate_oulad(demo_data_dir)


def test_checked_in_demo_data_matches_test_fixture(demo_data_dir: Path) -> None:
    checked_in_demo = Path(__file__).parents[1] / "data" / "demo"

    for filename in REQUIRED_COLUMNS:
        assert (checked_in_demo / filename).read_bytes() == (demo_data_dir / filename).read_bytes()
