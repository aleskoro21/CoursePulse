"""Product metric queries for the CoursePulse warehouse."""

from coursepulse.metrics.funnel import CourseFilter, get_funnel
from coursepulse.metrics.retention import get_retention
from coursepulse.metrics.segments import SegmentDimension, get_segments

__all__ = [
    "CourseFilter",
    "SegmentDimension",
    "get_funnel",
    "get_retention",
    "get_segments",
]
