CREATE OR REPLACE TABLE weekly_activity AS
WITH first_activity AS (
    SELECT
        code_module,
        code_presentation,
        id_student,
        MIN(date) AS first_activity_date
    FROM raw_student_vle
    GROUP BY code_module, code_presentation, id_student
)
SELECT
    sv.code_module,
    sv.code_presentation,
    sv.id_student,
    first_activity_date,
    FLOOR((sv.date - first_activity_date) / 7)::INTEGER AS cohort_week,
    SUM(sv.sum_click) AS clicks,
    COUNT(DISTINCT sv.date) AS active_days
FROM raw_student_vle AS sv
JOIN first_activity AS first_activity
    ON sv.code_module = first_activity.code_module
    AND sv.code_presentation = first_activity.code_presentation
    AND sv.id_student = first_activity.id_student
GROUP BY
    sv.code_module,
    sv.code_presentation,
    sv.id_student,
    first_activity_date,
    FLOOR((sv.date - first_activity_date) / 7)::INTEGER;
