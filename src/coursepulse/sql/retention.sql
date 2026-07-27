WITH filtered_activity AS (
    SELECT
        code_module,
        code_presentation,
        id_student,
        FLOOR(first_activity_date / 7)::INTEGER AS cohort_start,
        cohort_week AS week
    FROM weekly_activity
    WHERE (? IS NULL OR code_module = ?)
        AND (? IS NULL OR code_presentation = ?)
),
cohort_sizes AS (
    SELECT code_module, code_presentation, cohort_start, COUNT(*) AS cohort_size
    FROM filtered_activity
    WHERE week = 0
    GROUP BY code_module, code_presentation, cohort_start
),
weekly_retained AS (
    SELECT code_module, code_presentation, cohort_start, week, COUNT(*) AS retained_students
    FROM filtered_activity
    GROUP BY code_module, code_presentation, cohort_start, week
),
week_bounds AS (
    SELECT code_module, code_presentation, cohort_start, MAX(week) AS max_week
    FROM filtered_activity
    GROUP BY code_module, code_presentation, cohort_start
),
calendar AS (
    SELECT
        bounds.code_module,
        bounds.code_presentation,
        bounds.cohort_start,
        range.week
    FROM week_bounds AS bounds
    CROSS JOIN LATERAL generate_series(0, bounds.max_week) AS range(week)
)
SELECT
    calendar.code_module,
    calendar.code_presentation,
    calendar.cohort_start,
    calendar.week,
    cohort_sizes.cohort_size,
    COALESCE(weekly_retained.retained_students, 0) AS retained_students,
    COALESCE(weekly_retained.retained_students, 0)::DOUBLE / cohort_sizes.cohort_size AS retention
FROM calendar
JOIN cohort_sizes USING (code_module, code_presentation, cohort_start)
LEFT JOIN weekly_retained USING (code_module, code_presentation, cohort_start, week)
ORDER BY code_module, code_presentation, cohort_start, week;
