"""Streamlit interface for the CoursePulse analytical warehouse."""

# mypy: disable-error-code=import-untyped

import json
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import duckdb
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from coursepulse.insights.narrative import Insight, funnel_insight, segment_insight
from coursepulse.metrics import CourseFilter, get_funnel, get_retention, get_segments
from coursepulse.metrics.segments import SegmentDimension
from coursepulse.modeling.features import FEATURE_COLUMNS
from coursepulse.modeling.train import Coefficient, ModelReport, resolve_model_artifacts
from coursepulse.warehouse.build import build_warehouse

PAGES = ["Обзор", "Воронка", "Удержание", "Сегменты", "Риск ухода"]
BUILD_COMMAND = (
    "uv run coursepulse warehouse build --source data/demo --output artifacts/coursepulse.duckdb"
)
TRAIN_COMMAND = "uv run coursepulse model train"

BACKGROUND = "#F5F7F4"
SURFACE = "#FFFFFF"
TEXT = "#17211B"
MUTED = "#68736C"
PRIMARY = "#176B45"
WARNING = "#C9702B"
DANGER = "#B84236"
GRID = "#DCE2DD"
RETENTION_SCALE = [[0.0, "#FFFFFF"], [0.5, "#DDE9E1"], [1.0, "#9DBFAA"]]
STUDENT_COURSE_REQUIRED_COLUMNS = {
    "code_module",
    "code_presentation",
    "clicks_total",
    "submitted_first_assessment_14d",
    "submitted_first_assessment",
    "activated",
    "regular_learner",
    "completed",
    "churned",
    "age_band",
    "region",
    "highest_education",
    "disability",
    "num_of_prev_attempts",
    *FEATURE_COLUMNS,
}
WEEKLY_ACTIVITY_REQUIRED_COLUMNS = {
    "code_module",
    "code_presentation",
    "id_student",
    "first_activity_date",
    "cohort_week",
}

STEP_LABELS = {
    "registered": "Зарегистрированы",
    "vle_started": "Начали работу",
    "first_assessment": "Сдали первое задание",
    "activated": "Активировались",
    "regular_learning": "Учатся регулярно",
    "completed": "Завершили курс",
}
DIMENSIONS: dict[str, SegmentDimension] = {
    "Возраст": "age_band",
    "Регион": "region",
    "Образование": "highest_education",
    "Инвалидность": "disability",
    "Предыдущие попытки": "num_of_prev_attempts",
}
OUTCOME_LABELS = {
    "activation_rate": "Активация",
    "completion_rate": "Завершение",
    "churn_rate": "Уход",
}
FEATURE_LABELS = {
    "clicks_14d": "Клики за 14 дней",
    "active_days_14d": "Активные дни",
    "content_types_14d": "Типы материалов",
    "submitted_first_assessment_14d": "Первое задание",
    "num_of_prev_attempts": "Предыдущие попытки",
    "studied_credits": "Учебные кредиты",
    "age_band": "Возраст",
    "highest_education": "Образование",
    "imd_band": "Индекс депривации",
    "disability": "Инвалидность",
}


@st.cache_resource(show_spinner=False)
def open_database(path: Path) -> duckdb.DuckDBPyConnection:
    """Open the analytical database as a cached read-only resource."""
    return duckdb.connect(str(path), read_only=True)


@st.cache_data(show_spinner=False)
def load_model_report(path: Path) -> ModelReport:
    """Load a published report into the typed model contract."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Model report must be a JSON object")
    coefficient_payload = payload.pop("coefficients", None)
    if not isinstance(coefficient_payload, list):
        raise ValueError("Model report coefficients must be a list")
    coefficients = tuple(Coefficient(**item) for item in coefficient_payload)
    if "confusion_matrix" not in payload or "train_presentations" not in payload:
        raise ValueError("Model report is missing required fields")
    matrix_rows = tuple(tuple(int(value) for value in row) for row in payload["confusion_matrix"])
    payload["confusion_matrix"] = cast(tuple[tuple[int, int], tuple[int, int]], matrix_rows)
    payload["train_presentations"] = tuple(payload["train_presentations"])
    return ModelReport(coefficients=coefficients, **payload)


@st.cache_resource(show_spinner=False)
def load_model(path: Path) -> Any:
    """Load the published churn pipeline once per artifact path."""
    return joblib.load(path)


def _apply_page_style() -> None:
    st.markdown(
        f"""
        <style>
        :root {{
            color-scheme: light;
        }}
        html, body, [class*="css"] {{
            font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        .stMainBlockContainer {{
            max-width: 1280px;
            padding-top: 32px;
            padding-bottom: 48px;
        }}
        h1, h2, h3 {{
            color: {TEXT};
            text-wrap: balance;
            letter-spacing: -0.02em;
        }}
        p, li, label {{
            text-wrap: pretty;
        }}
        [data-testid="stMetric"] {{
            min-height: 112px;
            padding: 16px;
            border-radius: 12px;
            background: {SURFACE};
            font-variant-numeric: tabular-nums;
        }}
        [data-testid="stMetricValue"] {{
            font-variant-numeric: tabular-nums;
        }}
        div[role="radiogroup"] {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px 16px;
        }}
        div[role="radiogroup"] label {{
            min-height: 44px;
            display: flex;
            align-items: center;
        }}
        button, input, select, textarea, [role="radio"] {{
            min-height: 44px;
        }}
        *:focus-visible {{
            outline: 3px solid {PRIMARY} !important;
            outline-offset: 2px !important;
        }}
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {{
            color: {MUTED};
            max-width: 72ch;
            opacity: 1;
        }}
        @media (max-width: 640px) {{
            .stMainBlockContainer {{
                padding: 24px 16px 40px;
            }}
            [data-testid="stMetric"] {{
                min-height: 96px;
            }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            *, *::before, *::after {{
                animation-duration: 0.01ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: 0.01ms !important;
                scroll-behavior: auto !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _chart_layout(
    *,
    height: int,
    x_title: str | None = None,
    y_title: str | None = None,
    show_legend: bool = False,
) -> dict[str, Any]:
    return {
        "height": height,
        "margin": {"l": 12, "r": 24, "t": 24, "b": 56},
        "paper_bgcolor": BACKGROUND,
        "plot_bgcolor": SURFACE,
        "font": {"family": "system-ui, sans-serif", "color": TEXT, "size": 13},
        "showlegend": show_legend,
        "hoverlabel": {"bgcolor": SURFACE, "font_color": TEXT},
        "xaxis": {
            "title": x_title,
            "gridcolor": GRID,
            "zerolinecolor": GRID,
            "automargin": True,
        },
        "yaxis": {
            "title": y_title,
            "gridcolor": GRID,
            "zerolinecolor": GRID,
            "automargin": True,
        },
    }


def _render_chart(figure: go.Figure, *, summary: str, key: str) -> None:
    st.caption(f"Текстовое резюме графика: {summary}")
    st.plotly_chart(
        figure,
        width="stretch",
        key=key,
        config={
            "displaylogo": False,
            "responsive": True,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        },
    )


def _format_count(value: int | float) -> str:
    return f"{int(value):,}".replace(",", " ")


def _format_percent(value: float) -> str:
    return f"{value:.1%}".replace(".", ",")


def _empty_insight(message: str) -> Insight:
    return Insight(
        observation=message,
        audience_size=0,
        limitation="Без наблюдений нельзя оценить различия.",
        hypothesis="Изменить фильтры или собрать больше наблюдений и повторить расчёт.",
    )


def _render_insight(insight: Insight, *, title: str = "Проверяемый вывод") -> None:
    st.subheader(title)
    st.markdown(f"**Наблюдение:** {insight.observation}")
    st.markdown(f"**Размер аудитории:** {_format_count(insight.audience_size)}")
    st.markdown(f"**Ограничение:** {insight.limitation}")
    st.markdown(f"**Гипотеза:** {insight.hypothesis}")


def _database_path() -> Path:
    return Path(os.getenv("COURSEPULSE_DATABASE", "artifacts/coursepulse.duckdb"))


def _artifact_dir() -> Path:
    return Path(os.getenv("COURSEPULSE_ARTIFACT_DIR", "artifacts"))


def _require_database() -> duckdb.DuckDBPyConnection:
    path = _database_path()
    try:
        if not path.is_file():
            demo = Path(__file__).parents[2] / "data" / "demo"
            build_warehouse(demo, path)
        connection = open_database(path)
        _validate_warehouse_contract(connection)
        return connection
    except (duckdb.Error, OSError, ValueError):
        st.error(f"База данных недоступна. Выполните: `{BUILD_COMMAND}`")
        st.stop()


def _table_columns(connection: duckdb.DuckDBPyConnection, table: str) -> set[str]:
    rows = connection.execute(f"PRAGMA table_info('{table}')").fetchall()
    return {str(row[1]) for row in rows}


def _validate_warehouse_contract(connection: duckdb.DuckDBPyConnection) -> None:
    student_columns = _table_columns(connection, "student_course")
    missing_student = STUDENT_COURSE_REQUIRED_COLUMNS.difference(student_columns)
    weekly_columns = _table_columns(connection, "weekly_activity")
    missing_weekly = WEEKLY_ACTIVITY_REQUIRED_COLUMNS.difference(weekly_columns)
    if missing_student or missing_weekly:
        missing = sorted(missing_student.union(missing_weekly))
        raise ValueError(f"Warehouse is missing required columns: {', '.join(missing)}")


def _filter_options(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[list[str], dict[str, list[str]]]:
    frame = connection.execute(
        """
        SELECT DISTINCT code_module, code_presentation
        FROM student_course
        ORDER BY code_module, code_presentation
        """
    ).fetchdf()
    modules = [str(value) for value in frame["code_module"].tolist()]
    unique_modules = list(dict.fromkeys(modules))
    presentations: dict[str, list[str]] = {}
    for module, group in frame.groupby("code_module", sort=True):
        presentations[str(module)] = sorted(
            str(value) for value in group["code_presentation"].unique()
        )
    return unique_modules, presentations


def _render_filters(connection: duckdb.DuckDBPyConnection) -> CourseFilter:
    modules, presentations_by_module = _filter_options(connection)
    st.sidebar.header("Фильтры")
    module_label = st.sidebar.selectbox(
        "Курс",
        ["Все курсы", *modules],
        help="Ограничивает все метрики выбранным учебным модулем.",
    )
    module = None if module_label == "Все курсы" else module_label
    if module is None:
        presentation_values = sorted(
            {item for values in presentations_by_module.values() for item in values}
        )
    else:
        presentation_values = presentations_by_module.get(module, [])
    presentation_label = st.sidebar.selectbox(
        "Набор",
        ["Все наборы", *presentation_values],
        help="Набор соответствует запуску курса в OULAD.",
    )
    presentation = None if presentation_label == "Все наборы" else presentation_label
    st.sidebar.caption("Фильтры применяются к аналитике и распределению риска.")
    return CourseFilter(module=module, presentation=presentation)


def _overview_metrics(connection: duckdb.DuckDBPyConnection, filters: CourseFilter) -> pd.Series:
    query = """
        SELECT
            COUNT(*) AS students,
            AVG(CASE WHEN activated THEN 1.0 ELSE 0.0 END) AS activation_rate,
            AVG(CASE WHEN completed THEN 1.0 ELSE 0.0 END) AS completion_rate,
            AVG(CASE WHEN churned THEN 1.0 ELSE 0.0 END) AS churn_rate
        FROM student_course
        WHERE (? IS NULL OR code_module = ?)
          AND (? IS NULL OR code_presentation = ?)
    """
    parameters = [
        filters.module,
        filters.module,
        filters.presentation,
        filters.presentation,
    ]
    frame = connection.execute(query, parameters).fetchdf()
    return frame.iloc[0]


def _render_overview(connection: duckdb.DuckDBPyConnection, filters: CourseFilter) -> None:
    st.header("Обзор")
    metrics = _overview_metrics(connection, filters)
    students = int(metrics["students"])
    if students == 0:
        st.info("Для выбранных фильтров нет наблюдений. Выберите другой курс или набор.")
        _render_insight(_empty_insight("Для выбранных фильтров нет наблюдений."))
        return

    kpi_columns = st.columns(4)
    kpi_columns[0].metric("Студенты", _format_count(students), border=True)
    kpi_columns[1].metric(
        "Активация", _format_percent(float(metrics["activation_rate"])), border=True
    )
    kpi_columns[2].metric(
        "Завершение", _format_percent(float(metrics["completion_rate"])), border=True
    )
    kpi_columns[3].metric("Уход", _format_percent(float(metrics["churn_rate"])), border=True)

    funnel = get_funnel(connection, filters)
    insight = funnel_insight(funnel)
    st.subheader("Наибольшая потеря воронки")
    if insight.audience_size:
        st.write(insight.observation)
    else:
        st.info("Переходы воронки пока нельзя сравнить.")
    st.caption("Активация требует входа в учебную среду и сдачи первого задания в первые 14 дней.")
    _render_insight(insight)


def _render_funnel(connection: duckdb.DuckDBPyConnection, filters: CourseFilter) -> None:
    st.header("Воронка")
    funnel = get_funnel(connection, filters)
    if funnel.empty or int(funnel["students"].max()) == 0:
        st.info("Для выбранных фильтров воронка пуста. Выберите другой курс или набор.")
        _render_insight(_empty_insight("Для выбранных фильтров воронка пуста."))
        return

    labels = [STEP_LABELS.get(str(step), str(step)) for step in funnel["step"]]
    counts = funnel["students"].astype(int).tolist()
    text = [
        f"{_format_count(count)}  |  {_format_percent(float(conversion))}"
        for count, conversion in zip(
            funnel["students"], funnel["conversion_from_previous"], strict=True
        )
    ]
    figure = go.Figure(
        go.Bar(
            x=counts,
            y=labels,
            orientation="h",
            marker_color=PRIMARY,
            text=text,
            textposition="auto",
            hovertemplate="%{y}<br>%{x:,} студентов<extra></extra>",
        )
    )
    figure.update_layout(**_chart_layout(height=420, x_title="Студенты"))
    figure.update_yaxes(autorange="reversed")
    first_count = counts[0]
    final_count = counts[-1]
    _render_chart(
        figure,
        summary=(
            f"От регистрации до завершения дошли {_format_count(final_count)} "
            f"из {_format_count(first_count)} студентов."
        ),
        key="funnel_chart",
    )

    table = pd.DataFrame(
        {
            "Этап": labels,
            "Студенты": funnel["students"].astype(int),
            "Конверсия": funnel["conversion_from_previous"].astype(float),
            "Абсолютная потеря": funnel["lost_from_previous"].astype(int),
        }
    )
    st.subheader("Переходы между этапами")
    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        column_config={
            "Студенты": st.column_config.NumberColumn(format="localized"),
            "Конверсия": st.column_config.NumberColumn(format="percent"),
            "Абсолютная потеря": st.column_config.NumberColumn(format="localized"),
        },
    )
    _render_insight(funnel_insight(funnel))


def _retention_insight(frame: pd.DataFrame) -> Insight:
    if frame.empty:
        return _empty_insight("Для выбранных фильтров нет когорт удержания.")
    identity = ["code_module", "code_presentation", "cohort_start"]
    latest = frame.sort_values([*identity, "week"]).groupby(identity, as_index=False).tail(1)
    audience_size = int(latest["cohort_size"].sum())
    retained = int(latest["retained_students"].sum())
    rate = retained / audience_size if audience_size else 0.0
    return Insight(
        observation=(
            f"На последней доступной неделе каждой когорты остаются "
            f"{_format_count(retained)} из {_format_count(audience_size)} студентов "
            f"({_format_percent(rate)})."
        ),
        audience_size=audience_size,
        limitation=(
            "У когорт разная длина наблюдения, поэтому агрегат не сравнивает "
            "одинаковый срок обучения."
        ),
        hypothesis=(
            "Сравнить когорты на одной фиксированной неделе и проверить, сохраняется ли различие."
        ),
    )


def _render_retention(connection: duckdb.DuckDBPyConnection, filters: CourseFilter) -> None:
    st.header("Удержание")
    retention = get_retention(connection, filters)
    if retention.empty:
        st.info("Для выбранных фильтров нет когорт. Выберите другой курс или набор.")
        _render_insight(_retention_insight(retention))
        return

    retention["cohort_label"] = (
        retention["code_module"].astype(str)
        + " "
        + retention["code_presentation"].astype(str)
        + ", неделя "
        + retention["cohort_start"].astype(int).astype(str)
    )
    cohort_values = retention["cohort_label"].drop_duplicates().tolist()
    visible_cohorts = cohort_values[-12:]
    visible = retention.loc[retention["cohort_label"].isin(visible_cohorts)].copy()
    pivot = visible.pivot(index="cohort_label", columns="week", values="retention")
    pivot = pivot.sort_index()
    annotations = [
        {
            "x": int(week),
            "y": str(cohort),
            "text": _format_percent(float(value)),
            "showarrow": False,
            "font": {"color": TEXT, "size": 12},
        }
        for cohort in pivot.index
        for week, value in pivot.loc[cohort].items()
        if pd.notna(value)
    ]

    heatmap = go.Figure(
        go.Heatmap(
            z=pivot.to_numpy(),
            x=[int(value) for value in pivot.columns],
            y=[str(value) for value in pivot.index],
            colorscale=RETENTION_SCALE,
            zmin=0,
            zmax=1,
            colorbar={"title": "Доля", "tickformat": ".0%"},
            hovertemplate=(
                "Когорта %{y}<br>Неделя курса %{x}<br>Удержание %{z:.1%}<extra></extra>"
            ),
        )
    )
    heatmap.update_layout(
        **_chart_layout(
            height=max(360, 70 + len(pivot.index) * 42),
            x_title="Неделя курса",
            y_title="Неделя первого действия",
        ),
        annotations=annotations,
    )
    _render_chart(
        heatmap,
        summary=(
            f"Показаны {len(pivot.index)} последних когорт. "
            "Каждая ячейка сообщает долю активных студентов."
        ),
        key="retention_heatmap",
    )

    st.subheader("Кривые крупных когорт")
    cohort_sizes = visible.groupby("cohort_label")["cohort_size"].max().sort_values(ascending=False)
    curve_cohorts = [str(value) for value in cohort_sizes.head(6).index]
    curve_frame = visible.loc[visible["cohort_label"].isin(curve_cohorts)]
    curve = go.Figure()
    line_styles = [
        (PRIMARY, "solid", "circle"),
        (WARNING, "dash", "square"),
        (DANGER, "dot", "diamond"),
        (PRIMARY, "longdash", "triangle-up"),
        (WARNING, "dashdot", "cross"),
        (DANGER, "longdashdot", "x"),
    ]
    for (color, dash, symbol), cohort in zip(line_styles, curve_cohorts, strict=False):
        group = curve_frame.loc[curve_frame["cohort_label"] == cohort].sort_values("week")
        curve.add_trace(
            go.Scatter(
                x=group["week"],
                y=group["retention"],
                mode="lines+markers",
                name=cohort,
                line={"color": color, "width": 2, "dash": dash},
                marker={"size": 7, "symbol": symbol, "color": color},
                hovertemplate=(
                    f"{cohort}<br>Неделя курса %{{x}}<br>Удержание %{{y:.1%}}<extra></extra>"
                ),
            )
        )
    curve_layout = _chart_layout(
        height=520,
        x_title="Неделя курса",
        y_title="Удержание",
        show_legend=True,
    )
    curve_layout["margin"] = {"l": 12, "r": 24, "t": 24, "b": 160}
    curve.update_layout(
        **curve_layout,
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 12},
        },
    )
    curve.update_yaxes(tickformat=".0%", range=[0, 1.05])
    _render_chart(
        curve,
        summary=(f"Сравниваются {len(curve_cohorts)} когорт с наибольшим исходным размером."),
        key="retention_curves",
    )

    with st.expander("Таблица удержания"):
        retention_table = visible[
            [
                "code_module",
                "code_presentation",
                "cohort_start",
                "week",
                "cohort_size",
                "retained_students",
                "retention",
            ]
        ].rename(
            columns={
                "cohort_start": "Неделя первого действия",
                "code_module": "Курс",
                "code_presentation": "Набор",
                "week": "Неделя курса",
                "cohort_size": "Размер когорты",
                "retained_students": "Активные студенты",
                "retention": "Удержание",
            }
        )
        st.dataframe(
            retention_table,
            width="stretch",
            hide_index=True,
            column_config={
                "Удержание": st.column_config.NumberColumn(format="percent"),
            },
        )
    _render_insight(_retention_insight(retention))


def _render_segments(connection: duckdb.DuckDBPyConnection, filters: CourseFilter) -> None:
    st.header("Сегменты")
    dimension_label = st.selectbox(
        "Разрез сегмента",
        list(DIMENSIONS),
        help="Малые группы менее 30 студентов подавляются.",
    )
    dimension = DIMENSIONS[dimension_label]
    segments = get_segments(connection, dimension, filters)
    if segments.empty:
        st.info("Для выбранных фильтров нет сегментов.")
        _render_insight(_empty_insight("Для выбранных фильтров нет сегментов."))
        return

    eligible = segments.loc[~segments["suppressed"]].copy()
    if eligible.empty:
        st.warning("Все группы содержат менее 30 студентов, показатели подавлены.")
    else:
        figure = go.Figure()
        colors = {
            "activation_rate": PRIMARY,
            "completion_rate": WARNING,
            "churn_rate": DANGER,
        }
        for rate_column, label in OUTCOME_LABELS.items():
            values = eligible[rate_column].astype(float)
            figure.add_trace(
                go.Bar(
                    x=values,
                    y=eligible["segment"].astype(str),
                    orientation="h",
                    name=label,
                    marker_color=colors[rate_column],
                    text=[_format_percent(value) for value in values],
                    textposition="auto",
                    hovertemplate=f"{label}: %{{x:.1%}}<extra></extra>",
                )
            )
        figure.update_layout(
            **_chart_layout(
                height=max(380, 120 + len(eligible) * 70),
                x_title="Доля студентов",
                show_legend=True,
            ),
            barmode="group",
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "left",
                "x": 0,
            },
        )
        figure.update_xaxes(tickformat=".0%", range=[0, 1])
        _render_chart(
            figure,
            summary=(f"Сравниваются {len(eligible)} групп по активации, завершению и уходу."),
            key=f"segments_{dimension}",
        )

    st.subheader("Размер выборки")
    size_table = segments[["segment", "students", "suppressed"]].rename(
        columns={
            "segment": dimension_label,
            "students": "Студенты",
            "suppressed": "Показатели подавлены",
        }
    )
    st.dataframe(size_table, width="stretch", hide_index=True)
    suppressed_count = int(segments["suppressed"].sum())
    st.caption(
        f"Подавлено групп: {suppressed_count}. Показатели групп менее 30 студентов не публикуются."
    )
    _render_insight(segment_insight(segments, dimension_label.lower()))


def _feature_label(feature: str) -> str:
    cleaned = feature.removeprefix("numeric__").removeprefix("categorical__")
    for source, label in FEATURE_LABELS.items():
        if cleaned == source:
            return label
        prefix = f"{source}_"
        if cleaned.startswith(prefix):
            category = cleaned.removeprefix(prefix)
            return f"{label}: {category}"
    return cleaned.replace("_", " ")


def _model_scoring_frame(
    connection: duckdb.DuckDBPyConnection, filters: CourseFilter
) -> pd.DataFrame:
    selected_columns = ["code_module", "code_presentation", *FEATURE_COLUMNS, "churned"]
    query = f"""
        SELECT {", ".join(selected_columns)}
        FROM student_course
        WHERE churned IS NOT NULL
          AND (? IS NULL OR code_module = ?)
          AND (? IS NULL OR code_presentation = ?)
    """
    parameters = [
        filters.module,
        filters.module,
        filters.presentation,
        filters.presentation,
    ]
    return connection.execute(query, parameters).fetchdf()


class ModelArtifactsError(RuntimeError):
    """Raised when the published model pair cannot support the risk page."""


def _validate_model_report(report: ModelReport) -> None:
    probabilities = {
        "roc_auc": report.roc_auc,
        "precision": report.precision,
        "recall": report.recall,
        "baseline_accuracy": report.baseline_accuracy,
        "threshold": report.threshold,
        "churn_rate_train": report.churn_rate_train,
        "churn_rate_test": report.churn_rate_test,
    }
    if any(
        not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0
        for value in probabilities.values()
    ):
        raise ValueError("Model report contains an invalid probability")
    if report.train_rows <= 0 or report.test_rows <= 0:
        raise ValueError("Model report row counts must be positive")
    if not report.code_module or not report.train_presentations or not report.test_presentation:
        raise ValueError("Model report must describe its temporal split")
    matrix = report.confusion_matrix
    if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
        raise ValueError("Model report confusion matrix must be 2 by 2")
    matrix_values = [int(value) for row in matrix for value in row]
    if any(value < 0 for value in matrix_values):
        raise ValueError("Model report confusion matrix cannot be negative")
    if sum(matrix_values) != report.test_rows:
        raise ValueError("Model report confusion matrix does not match test rows")
    if report.baseline_strategy != "most_frequent":
        raise ValueError("Model report uses an unsupported baseline")
    if not report.coefficients:
        raise ValueError("Model report must include coefficients")
    for coefficient in report.coefficients:
        if not coefficient.feature or not math.isfinite(float(coefficient.value)):
            raise ValueError("Model report contains an invalid coefficient")
        cleaned = coefficient.feature.removeprefix("numeric__").removeprefix("categorical__")
        if not any(
            cleaned == feature or cleaned.startswith(f"{feature}_") for feature in FEATURE_COLUMNS
        ):
            raise ValueError("Model report coefficient is outside the feature contract")


def _validate_model_contract(model: Any, code_module: str) -> None:
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is None or [str(value) for value in feature_names] != FEATURE_COLUMNS:
        raise ValueError("Published model uses a different feature contract")
    if not callable(getattr(model, "predict_proba", None)):
        raise TypeError("Published model does not provide predict_proba")
    if getattr(model, "coursepulse_code_module_", None) != code_module:
        raise ValueError("Published model course does not match its report")


def _prepare_model_page(
    connection: duckdb.DuckDBPyConnection, filters: CourseFilter
) -> tuple[ModelReport, pd.DataFrame]:
    try:
        if filters.module is None:
            raise ModelArtifactsError("Select one course before scoring")
        model_path, report_path = resolve_model_artifacts(_artifact_dir())
        report = load_model_report(report_path)
        model = load_model(model_path)
        _validate_model_report(report)
        _validate_model_contract(model, report.code_module)
        if filters.module != report.code_module:
            raise ModelArtifactsError(
                f"Published model is trained for {report.code_module}, not {filters.module}"
            )
        frame = _model_scoring_frame(connection, filters)
        missing = {
            "code_module",
            "code_presentation",
            "churned",
            *FEATURE_COLUMNS,
        }.difference(frame.columns)
        if missing:
            raise ValueError(
                f"Model scoring frame is missing columns: {', '.join(sorted(missing))}"
            )
        holdout = frame.loc[frame["code_presentation"] == report.test_presentation].copy()
        if holdout.empty:
            return report, holdout
        raw_probabilities = model.predict_proba(holdout[FEATURE_COLUMNS])
        probability_frame = pd.DataFrame(raw_probabilities)
        if probability_frame.shape != (len(holdout), 2):
            raise ValueError("Model prediction output must have two class columns")
        scores = pd.to_numeric(probability_frame.iloc[:, 1], errors="coerce")
        if scores.isna().any() or not scores.between(0.0, 1.0).all():
            raise ValueError("Model prediction output contains invalid probabilities")
        holdout["score"] = scores.tolist()
        holdout["outcome"] = holdout["churned"].map({False: "Остались", True: "Ушли"})
        if holdout["outcome"].isna().any():
            raise ValueError("Model scoring frame contains invalid churn outcomes")
        return report, holdout
    except ModelArtifactsError:
        raise
    except Exception as error:
        raise ModelArtifactsError("Published model pair is invalid") from error


def _filter_scope_label(filters: CourseFilter) -> str:
    module = f"курс {filters.module}" if filters.module else "все курсы"
    presentation = f"набор {filters.presentation}" if filters.presentation else "все наборы"
    return f"{module}, {presentation}"


def _model_insight(report: ModelReport) -> Insight:
    return Insight(
        observation=(
            f"На отложенном наборе {report.test_presentation} модель получила "
            f"ROC-AUC {_format_percent(report.roc_auc)} и полноту "
            f"{_format_percent(report.recall)}."
        ),
        audience_size=report.test_rows,
        limitation=(
            "Оценка получена на одном временном наборе. Вероятность риска "
            "не доказывает причину ухода."
        ),
        hypothesis=(
            "Проверить стабильность качества на следующем наборе и сравнить "
            "ошибки по крупным сегментам."
        ),
    )


def _render_confusion_matrix(report: ModelReport) -> None:
    values = [list(row) for row in report.confusion_matrix]
    matrix = go.Figure(
        go.Heatmap(
            z=values,
            x=["Прогноз: остаётся", "Прогноз: уходит"],
            y=["Факт: остаётся", "Факт: уходит"],
            colorscale=[[0.0, "#EEF3EF"], [1.0, PRIMARY]],
            text=values,
            texttemplate="%{text}",
            showscale=False,
            hovertemplate="%{y}<br>%{x}<br>%{z} студентов<extra></extra>",
        )
    )
    matrix.update_layout(**_chart_layout(height=360))
    _render_chart(
        matrix,
        summary=(
            f"Глобальная матрица ошибок рассчитана для {report.test_rows} студентов "
            f"при пороге {report.threshold:.2f}."
        ),
        key="model_confusion_matrix",
    )


def _render_model_coefficients(coefficients: Sequence[Coefficient]) -> None:
    ordered = list(reversed(coefficients))
    values = [item.value for item in ordered]
    labels = [_feature_label(item.feature) for item in ordered]
    coefficient_chart = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=[DANGER if value > 0 else PRIMARY for value in values],
            text=[f"{value:+.2f}" for value in values],
            textposition="auto",
            hovertemplate="%{y}<br>Коэффициент %{x:+.3f}<extra></extra>",
        )
    )
    coefficient_chart.update_layout(
        **_chart_layout(height=max(420, 100 + len(values) * 38), x_title="Коэффициент")
    )
    _render_chart(
        coefficient_chart,
        summary=(
            "Положительный коэффициент связан с ростом расчётного риска, "
            "отрицательный связан со снижением. Это не причинный эффект."
        ),
        key="model_coefficients",
    )


def _render_score_distribution(
    holdout: pd.DataFrame,
    report: ModelReport,
    filters: CourseFilter,
) -> None:
    st.caption(
        f"Выбранный сегмент: {_filter_scope_label(filters)}. "
        "Фильтры боковой панели применяются только к этому распределению."
    )
    if holdout.empty:
        st.info(
            f"В выбранном сегменте нет студентов из отложенного набора {report.test_presentation}."
        )
        return
    score_chart = go.Figure()
    for label, color in (("Остались", PRIMARY), ("Ушли", DANGER)):
        group = holdout.loc[holdout["outcome"] == label]
        score_chart.add_trace(
            go.Histogram(
                x=group["score"],
                name=label,
                marker={"color": color},
                opacity=0.78,
                nbinsx=12,
                hovertemplate=f"{label}<br>Риск %{{x:.1%}}<br>%{{y}} студентов<extra></extra>",
            )
        )
    score_chart.add_vline(
        x=report.threshold,
        line_width=2,
        line_dash="dash",
        line_color=WARNING,
        annotation_text=f"Порог {report.threshold:.0%}",
        annotation_position="top",
    )
    score_chart.update_layout(
        **_chart_layout(
            height=400,
            x_title="Расчётная вероятность ухода",
            y_title="Студенты",
            show_legend=True,
        ),
        barmode="overlay",
        legend={"orientation": "h", "y": 1.12, "x": 0},
    )
    score_chart.update_xaxes(tickformat=".0%", range=[0, 1])
    _render_chart(
        score_chart,
        summary=(
            f"В выбранном сегменте распределение рассчитано для {len(holdout)} "
            f"студентов отложенного набора {report.test_presentation}."
        ),
        key="model_score_distribution",
    )


def _render_churn(connection: duckdb.DuckDBPyConnection, filters: CourseFilter) -> None:
    st.header("Риск ухода")
    st.subheader("Временная оценка модели одного курса")
    st.caption(
        "ROC-AUC, Precision, Recall, матрица ошибок, Accuracy, базовая модель "
        "и коэффициенты относятся только к курсу из model report."
    )
    try:
        report, holdout = _prepare_model_page(connection, filters)
    except ModelArtifactsError as error:
        if filters.module is None:
            message = "Выберите курс AAA или другой курс, для которого опубликована модель."
        elif "trained for" in str(error):
            trained_course = str(error).split("trained for ", 1)[1].split(",", 1)[0]
            message = (
                f"Модель обучена для курса {trained_course}, выбран курс {filters.module}. "
                "Прогноз для другого курса не рассчитывается."
            )
        else:
            message = (
                "Модель недоступна. Для одного курса нужны минимум два потока, "
                "а train и test должны содержать оба класса исхода. "
                f"После проверки данных выполните: `{TRAIN_COMMAND} --module КОД_КУРСА`"
            )
        st.error(message)
        _render_insight(
            _empty_insight(
                "Прогноз не публикуется без проверяемого within-course временного теста."
            )
        )
        return

    metric_columns = st.columns(3)
    metric_columns[0].metric("ROC-AUC", _format_percent(report.roc_auc), border=True)
    metric_columns[1].metric(
        "Precision, точность сигналов ухода",
        _format_percent(report.precision),
        border=True,
    )
    metric_columns[2].metric(
        "Recall, полнота случаев ухода",
        _format_percent(report.recall),
        border=True,
    )
    st.caption(
        f"Глобальный отложенный набор: {report.test_presentation}. "
        f"Порог классификации: {report.threshold:.2f}."
    )

    st.subheader("Глобальная матрица ошибок")
    _render_confusion_matrix(report)

    true_negative, false_positive = report.confusion_matrix[0]
    false_negative, true_positive = report.confusion_matrix[1]
    st.caption(
        f"Глобальные ошибки при пороге {report.threshold:.2f}: "
        f"{false_positive} ложных тревог и {false_negative} пропусков ухода."
    )
    model_accuracy = (true_negative + true_positive) / report.test_rows if report.test_rows else 0.0
    st.subheader("Сравнение Accuracy с глобальной базовой моделью")
    baseline_chart = go.Figure(
        go.Bar(
            x=["Логистическая модель", "Частый класс"],
            y=[model_accuracy, report.baseline_accuracy],
            marker_color=[PRIMARY, MUTED],
            text=[
                _format_percent(model_accuracy),
                _format_percent(report.baseline_accuracy),
            ],
            textposition="auto",
            hovertemplate=("%{x}<br>Accuracy, общая доля верных ответов: %{y:.1%}<extra></extra>"),
        )
    )
    baseline_chart.update_layout(
        **_chart_layout(
            height=340,
            y_title="Accuracy, общая доля верных ответов",
        )
    )
    baseline_chart.update_yaxes(tickformat=".0%", range=[0, 1])
    _render_chart(
        baseline_chart,
        summary=(
            "Глобальная Accuracy, общая доля верных ответов: "
            f"модель {_format_percent(model_accuracy)}, частый класс "
            f"{_format_percent(report.baseline_accuracy)}."
        ),
        key="model_baseline",
    )

    st.subheader("Глобальные коэффициенты модели")
    st.caption(
        "Коэффициенты рассчитаны при глобальном обучении и не меняются при выборе курса или набора."
    )
    _render_model_coefficients(report.coefficients)

    st.subheader("Распределение риска в выбранном сегменте")
    _render_score_distribution(holdout, report, filters)
    _render_insight(_model_insight(report), title="Проверяемый вывод: глобальная оценка")


def main() -> None:
    st.set_page_config(
        page_title="CoursePulse",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="auto",
    )
    _apply_page_style()
    connection = _require_database()

    st.title("CoursePulse")
    st.caption("Продуктовая аналитика обучения на открытых данных OULAD")
    page = st.radio(
        "Раздел аналитики",
        PAGES,
        index=1,
        horizontal=True,
    )
    filters = _render_filters(connection)

    if page == "Обзор":
        _render_overview(connection, filters)
    elif page == "Воронка":
        _render_funnel(connection, filters)
    elif page == "Удержание":
        _render_retention(connection, filters)
    elif page == "Сегменты":
        _render_segments(connection, filters)
    else:
        _render_churn(connection, filters)


if __name__ == "__main__":
    main()
