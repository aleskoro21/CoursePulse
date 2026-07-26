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
    SELECT cohort_start, COUNT(*) AS cohort_size
    FROM filtered_activity
    WHERE week = 0
    GROUP BY cohort_start
),
weekly_retained AS (
    SELECT cohort_start, week, COUNT(*) AS retained_students
    FROM filtered_activity
    GROUP BY cohort_start, week
)
SELECT
    weekly_retained.cohort_start,
    weekly_retained.week,
    cohort_sizes.cohort_size,
    weekly_retained.retained_students,
    weekly_retained.retained_students::DOUBLE / cohort_sizes.cohort_size AS retention
FROM weekly_retained
JOIN cohort_sizes USING (cohort_start)
ORDER BY cohort_start, week;
