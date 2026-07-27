"""Feature selection and temporal splitting for churn modeling."""

import re
from dataclasses import dataclass
from typing import Protocol

import pandas as pd

FEATURE_COLUMNS = [
    "clicks_14d",
    "active_days_14d",
    "content_types_14d",
    "submitted_first_assessment_14d",
    "num_of_prev_attempts",
    "studied_credits",
    "age_band",
    "highest_education",
    "imd_band",
    "disability",
]


class FrameQueryConnection(Protocol):
    """DuckDB-compatible connection used to load the model input."""

    def execute(self, query: str) -> object: ...


class InsufficientPresentationsError(ValueError):
    """Raised when a temporal train/test split cannot be formed."""


@dataclass(frozen=True)
class TemporalSplit:
    """Train data and the most recent presentation reserved for evaluation."""

    train: pd.DataFrame
    test: pd.DataFrame
    train_presentations: tuple[str, ...]
    test_presentation: str


def load_model_frame(connection: FrameQueryConnection) -> pd.DataFrame:
    """Load the approved early-course features and churn target from DuckDB."""
    selected_columns = ["code_module", "code_presentation", *FEATURE_COLUMNS, "churned"]
    query = f"SELECT {', '.join(selected_columns)} FROM student_course WHERE churned IS NOT NULL"
    result = connection.execute(query)
    fetchdf = getattr(result, "fetchdf", None)
    if fetchdf is None:
        raise TypeError("Connection query result must provide fetchdf()")
    frame = fetchdf()
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Connection query did not return a pandas DataFrame")
    return frame


def _presentation_sort_key(presentation: str) -> tuple[int, str]:
    match = re.fullmatch(r"(\d+)(.*)", presentation)
    if match is None:
        raise ValueError(f"Invalid presentation code: {presentation!r}")
    return int(match.group(1)), match.group(2)


def split_by_presentation(frame: pd.DataFrame) -> TemporalSplit:
    """Hold out the latest presentation within one course."""
    required = {"code_module", "code_presentation"}
    if not required.issubset(frame.columns):
        raise ValueError("Model frame must contain code_module and code_presentation")
    modules = frame["code_module"].dropna().astype(str).unique()
    if len(modules) != 1:
        raise InsufficientPresentationsError(
            "Training must be scoped to exactly one course for a within-course split"
        )

    presentations = tuple(
        sorted(
            (str(value) for value in frame["code_presentation"].dropna().unique()),
            key=_presentation_sort_key,
        )
    )
    if len(presentations) < 2:
        raise InsufficientPresentationsError(
            "At least two presentations are required for a temporal split"
        )

    test_presentation = presentations[-1]
    train_presentations = presentations[:-1]
    presentation_values = frame["code_presentation"].astype(str)
    return TemporalSplit(
        train=frame.loc[presentation_values.isin(train_presentations)].copy(),
        test=frame.loc[presentation_values == test_presentation].copy(),
        train_presentations=train_presentations,
        test_presentation=test_presentation,
    )
