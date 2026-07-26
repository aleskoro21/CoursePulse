"""Learning funnel metrics."""

from dataclasses import dataclass
from importlib import resources

import duckdb
import pandas as pd


@dataclass(frozen=True)
class CourseFilter:
    """Optional course and presentation filters for warehouse metrics."""

    module: str | None = None
    presentation: str | None = None


def _sql_resource(filename: str) -> str:
    """Read a packaged SQL query without depending on the caller's cwd."""
    return resources.files("coursepulse.sql").joinpath(filename).read_text(encoding="utf-8")


def _filter_parameters(filters: CourseFilter) -> list[str | None]:
    """Return values for the fixed, positional course predicates."""
    return [
        filters.module,
        filters.module,
        filters.presentation,
        filters.presentation,
    ]


def get_funnel(
    connection: duckdb.DuckDBPyConnection, filters: CourseFilter
) -> pd.DataFrame:
    """Return cumulative funnel sizes and transition metrics for selected courses."""
    result = connection.execute(
        _sql_resource("funnel.sql"), _filter_parameters(filters)
    ).fetchdf()
    result = result.sort_values("position").reset_index(drop=True)
    result["students"] = result["students"].astype(int)
    result["conversion_from_previous"] = (
        result["students"] / result["students"].shift(1)
    ).fillna(1.0)
    result["lost_from_previous"] = (
        result["students"].shift(1) - result["students"]
    ).fillna(0).astype(int)
    return result
