"""Evidence-based narrative templates built from calculated metric frames."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Insight:
    """A measured observation with its limits and a next observation to collect."""

    observation: str
    audience_size: int
    limitation: str
    hypothesis: str


_STEP_LABELS = {
    "registered": "регистрацией",
    "vle_started": "первым входом в учебную среду",
    "first_assessment": "первым заданием",
    "activated": "активацией",
    "regular_learning": "регулярным обучением",
    "completed": "завершением курса",
}
_RATE_COLUMNS = ("completion_rate", "activation_rate", "churn_rate")


def _insufficient_data_insight() -> Insight:
    return Insight(
        observation="Недостаточно данных для надёжного сравнения.",
        audience_size=0,
        limitation="Без наблюдений нельзя оценить различия между группами.",
        hypothesis="Собрать больше наблюдений и повторить расчёт.",
    )


def funnel_insight(frame: pd.DataFrame) -> Insight:
    """Describe the largest measured change between consecutive funnel steps."""
    required_columns = {"step", "lost_from_previous"}
    if frame.empty or not required_columns.issubset(frame.columns):
        return _insufficient_data_insight()

    losses = pd.to_numeric(frame["lost_from_previous"], errors="coerce")
    if losses.dropna().empty:
        return _insufficient_data_insight()

    position = int(losses.abs().argmax())
    row = frame.iloc[position]
    change = int(losses.iloc[position])
    step = str(row["step"])
    step_label = _STEP_LABELS.get(step, step)
    audience_size = abs(change)

    if change >= 0:
        observation = (
            f"Перед этапом «{step_label}» зафиксирована наибольшая потеря: "
            f"{audience_size} студентов."
        )
    else:
        observation = (
            f"Перед этапом «{step_label}» зафиксировано наибольшее изменение: "
            f"число студентов выросло на {audience_size}."
        )

    return Insight(
        observation=observation,
        audience_size=audience_size,
        limitation="Наблюдаемая разница не доказывает причину ухода студентов.",
        hypothesis=(
            "Собрать события пути до первого задания и сравнить их у студентов, "
            "которые прошли и не прошли этот этап."
        ),
    )


def segment_insight(frame: pd.DataFrame, dimension_label: str) -> Insight:
    """Compare the two most different nonsuppressed groups by one measured rate."""
    required_columns = {"students", "suppressed"}
    rate_columns = [column for column in _RATE_COLUMNS if column in frame]
    if frame.empty or not rate_columns or not required_columns.issubset(frame.columns):
        return _insufficient_data_insight()
    dimension_column = _dimension_column(frame, dimension_label)
    if dimension_column is None:
        return _insufficient_data_insight()

    eligible = frame.loc[
        ~frame["suppressed"].fillna(True).astype(bool), ["students", *rate_columns]
    ].copy()
    eligible["students"] = pd.to_numeric(eligible["students"], errors="coerce")
    eligible = eligible.dropna(subset=["students"])
    for column in rate_columns:
        eligible[column] = pd.to_numeric(eligible[column], errors="coerce")

    rate_column, gap = _rate_column_with_largest_gap(eligible, rate_columns)
    if rate_column is None:
        return _insufficient_data_insight()

    eligible[dimension_column] = frame.loc[eligible.index, dimension_column].astype(str)
    comparable = eligible.dropna(subset=[rate_column])
    total_students = int(eligible["students"].sum())
    if gap == 0:
        return Insight(
            observation=(
                f"По показателю «{_metric_label(rate_column)}» в разрезе "
                f"«{dimension_label}» нет наблюдаемой разницы между доступными группами."
            ),
            audience_size=total_students,
            limitation="Равные значения не доказывают отсутствие различий по другим данным.",
            hypothesis=(
                f"Собрать больше наблюдений по признаку «{dimension_label}» и повторить "
                "расчёт."
            ),
        )

    ascending = rate_column == "churn_rate"
    ordered = comparable.sort_values(rate_column, ascending=ascending, kind="stable")
    first = ordered.iloc[0]
    last = ordered.iloc[-1]
    first_size = int(first["students"])
    last_size = int(last["students"])
    audience_size = first_size + last_size
    first_rate = float(first[rate_column]) * 100
    last_rate = float(last[rate_column]) * 100
    metric_label = _metric_label(rate_column)

    return Insight(
        observation=(
            f"По показателю «{metric_label}» в разрезе «{dimension_label}» различаются "
            f"группы «{first[dimension_column]}» ({first_size} студентов, {first_rate:.1f}%) "
            f"и «{last[dimension_column]}» ({last_size} студентов, {last_rate:.1f}%)."
        ),
        audience_size=audience_size,
        limitation=(
            "Разница между сегментами не доказывает причину и не включает "
            "подавленные малые группы."
        ),
        hypothesis=(
            f"Собрать больше наблюдений по признаку «{dimension_label}» и проверить, "
            "сохраняется ли разница при следующем расчёте."
        ),
    )


def _rate_column_with_largest_gap(
    frame: pd.DataFrame, rate_columns: list[str]
) -> tuple[str | None, float]:
    """Return the rate with the largest measured max-min gap across eligible groups."""
    gaps: dict[str, float] = {}
    for column in rate_columns:
        values = frame[column].dropna()
        if len(values) >= 2:
            gaps[column] = float(values.max() - values.min())
    if not gaps:
        return None, 0.0
    rate_column = max(gaps, key=gaps.__getitem__)
    return rate_column, gaps[rate_column]


def _dimension_column(frame: pd.DataFrame, dimension_label: str) -> str | None:
    """Use the dimension column when available, otherwise use the first label column."""
    if dimension_label in frame.columns:
        return dimension_label
    candidates = [
        column
        for column in frame.columns
        if column not in {"students", "suppressed", *_RATE_COLUMNS}
    ]
    if not candidates:
        return None
    return candidates[0]


def _metric_label(rate_column: str) -> str:
    """Return the Russian label for a measured segment rate."""
    return {
        "completion_rate": "доля завершивших курс",
        "activation_rate": "доля активировавшихся",
        "churn_rate": "доля прекративших обучение",
    }[rate_column]
