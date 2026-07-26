"""Weekly cohort retention metrics."""

import duckdb
import pandas as pd

from coursepulse.metrics.funnel import CourseFilter, _filter_parameters, _sql_resource


def get_retention(
    connection: duckdb.DuckDBPyConnection, filters: CourseFilter
) -> pd.DataFrame:
    """Return weekly retention using each cohort's week-zero size as denominator."""
    return connection.execute(
        _sql_resource("retention.sql"), _filter_parameters(filters)
    ).fetchdf()
