"""Validation for the CSV files published with the OULAD dataset."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS: dict[str, set[str]] = {
    "courses.csv": {"code_module", "code_presentation", "module_presentation_length"},
    "assessments.csv": {
        "code_module",
        "code_presentation",
        "id_assessment",
        "assessment_type",
        "date",
        "weight",
    },
    "studentAssessment.csv": {
        "id_assessment",
        "id_student",
        "date_submitted",
        "is_banked",
        "score",
    },
    "studentInfo.csv": {
        "code_module",
        "code_presentation",
        "id_student",
        "gender",
        "region",
        "highest_education",
        "imd_band",
        "age_band",
        "num_of_prev_attempts",
        "studied_credits",
        "disability",
        "final_result",
    },
    "studentRegistration.csv": {
        "code_module",
        "code_presentation",
        "id_student",
        "date_registration",
        "date_unregistration",
    },
    "studentVle.csv": {
        "code_module",
        "code_presentation",
        "id_student",
        "id_site",
        "date",
        "sum_click",
    },
    "vle.csv": {
        "id_site",
        "code_module",
        "code_presentation",
        "activity_type",
        "week_from",
        "week_to",
    },
}


class DataValidationError(ValueError):
    """Raised when a directory does not meet the OULAD source contract."""


@dataclass(frozen=True)
class ValidationReport:
    files: int
    rows: dict[str, int]


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        raise DataValidationError(f"Could not read {path.name}: {error}") from error


def _validate_columns(filename: str, frame: pd.DataFrame) -> None:
    missing = sorted(REQUIRED_COLUMNS[filename] - set(frame.columns))
    if missing:
        raise DataValidationError(f"{filename} is missing required columns: {', '.join(missing)}")


def _validate_student_identity(frame: pd.DataFrame) -> None:
    identity = ["code_module", "code_presentation", "id_student"]
    if frame.duplicated(subset=identity).any():
        raise DataValidationError("studentInfo.csv has duplicate student-course-presentation rows")


def _validate_vle_dates(frame: pd.DataFrame) -> None:
    dates = pd.to_numeric(frame["date"], errors="coerce")
    if dates.isna().any():
        raise DataValidationError("studentVle.csv has non-numeric date values")
    first_14_days = dates[(dates >= 0) & (dates <= 13)]
    if first_14_days.empty:
        raise DataValidationError("studentVle.csv has no dates in the 0-13 day activity input")


def _validate_final_results(frame: pd.DataFrame) -> None:
    allowed = {"Pass", "Fail", "Withdrawn", "Distinction"}
    values = frame["final_result"].dropna().astype(str).str.strip()
    unknown = sorted(set(values[values.ne("")]).difference(allowed))
    if unknown:
        raise DataValidationError(
            f"studentInfo.csv has unknown final_result values: {', '.join(unknown)}"
        )


def validate_oulad(data_dir: Path) -> ValidationReport:
    """Check that *data_dir* has the required OULAD CSV contract."""
    source = Path(data_dir)
    if not source.is_dir():
        raise DataValidationError(f"OULAD data directory does not exist: {source}")

    rows: dict[str, int] = {}
    frames: dict[str, pd.DataFrame] = {}
    for filename in REQUIRED_COLUMNS:
        path = source / filename
        if not path.is_file():
            raise DataValidationError(f"Missing required OULAD file: {filename}")
        frame = _read_csv(path)
        _validate_columns(filename, frame)
        rows[filename] = len(frame)
        frames[filename] = frame

    _validate_student_identity(frames["studentInfo.csv"])
    _validate_final_results(frames["studentInfo.csv"])
    _validate_vle_dates(frames["studentVle.csv"])
    return ValidationReport(files=len(REQUIRED_COLUMNS), rows=rows)
