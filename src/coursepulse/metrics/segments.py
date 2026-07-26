"""Outcome rates by supported student segments."""

from typing import Literal

import duckdb
import pandas as pd

from coursepulse.metrics.funnel import CourseFilter, _filter_parameters, _sql_resource

SegmentDimension = Literal[
    "age_band",
    "region",
    "highest_education",
    "disability",
    "num_of_prev_attempts",
]

_DIMENSION_COLUMNS: dict[SegmentDimension, str] = {
    "age_band": "age_band",
    "region": "region",
    "highest_education": "highest_education",
    "disability": "disability",
    "num_of_prev_attempts": "num_of_prev_attempts",
}
_RATE_COLUMNS = ["activation_rate", "completion_rate", "churn_rate"]


def _dimension_column(dimension: SegmentDimension) -> str:
    """Return a SQL identifier from the fixed dimension allowlist."""
    try:
        return _DIMENSION_COLUMNS[dimension]
    except KeyError as error:
        raise ValueError(f"Unsupported segment dimension: {dimension}") from error


def get_segments(
    connection: duckdb.DuckDBPyConnection,
    dimension: SegmentDimension,
    filters: CourseFilter,
) -> pd.DataFrame:
    """Return outcome rates for one allowed dimension with small cells suppressed."""
    statement = _sql_resource("segments.sql").format(dimension=_dimension_column(dimension))
    result = connection.execute(statement, _filter_parameters(filters)).fetchdf()
    result["students"] = result["students"].astype(int)
    result[_RATE_COLUMNS] = result[_RATE_COLUMNS].astype("Float64")
    suppressed = result["students"] < 30
    result.loc[suppressed, _RATE_COLUMNS] = pd.NA
    result["suppressed"] = suppressed
    return result
