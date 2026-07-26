CREATE OR REPLACE TABLE student_course AS
WITH registrations AS (
    SELECT
        code_module,
        code_presentation,
        id_student,
        MIN(date_registration) AS date_registration,
        MAX(date_unregistration) AS date_unregistration
    FROM raw_student_registration
    GROUP BY code_module, code_presentation, id_student
),
vle_activity AS (
    SELECT
        sv.code_module,
        sv.code_presentation,
        sv.id_student,
        SUM(CASE WHEN sv.date BETWEEN 0 AND 13 THEN sv.sum_click ELSE 0 END) AS clicks_14d,
        SUM(sv.sum_click) AS clicks_total,
        COUNT(DISTINCT CASE WHEN sv.date BETWEEN 0 AND 13 THEN sv.date END) AS active_days_14d,
        COUNT(DISTINCT CASE WHEN sv.date BETWEEN 0 AND 13 THEN v.activity_type END)
            AS content_types_14d,
        COUNT(DISTINCT CASE WHEN sv.date >= 0 THEN FLOOR(sv.date / 7) END) AS weeks_active
    FROM raw_student_vle AS sv
    LEFT JOIN raw_vle AS v
        ON sv.id_site = v.id_site
        AND sv.code_module = v.code_module
        AND sv.code_presentation = v.code_presentation
    GROUP BY sv.code_module, sv.code_presentation, sv.id_student
),
first_assessments AS (
    SELECT code_module, code_presentation, id_assessment, date AS first_assessment_date
    FROM (
        SELECT
            code_module,
            code_presentation,
            id_assessment,
            date,
            ROW_NUMBER() OVER (
                PARTITION BY code_module, code_presentation
                ORDER BY date NULLS LAST, id_assessment
            ) AS assessment_order
        FROM raw_assessments
    )
    WHERE assessment_order = 1
),
first_submissions AS (
    SELECT
        fa.code_module,
        fa.code_presentation,
        sa.id_student,
        BOOL_OR(sa.date_submitted BETWEEN 0 AND 13) AS submitted_first_assessment_14d
    FROM first_assessments AS fa
    JOIN raw_student_assessment AS sa ON sa.id_assessment = fa.id_assessment
    GROUP BY fa.code_module, fa.code_presentation, sa.id_student
),
early_scores AS (
    SELECT
        assessment.code_module,
        assessment.code_presentation,
        submission.id_student,
        AVG(CASE WHEN submission.date_submitted BETWEEN 0 AND 13 THEN submission.score END)
            AS early_average_score
    FROM raw_assessments AS assessment
    JOIN raw_student_assessment AS submission
        ON submission.id_assessment = assessment.id_assessment
    GROUP BY assessment.code_module, assessment.code_presentation, submission.id_student
)
SELECT
    student.code_module,
    student.code_presentation,
    student.id_student,
    registration.date_registration,
    registration.date_unregistration,
    course.module_presentation_length,
    COALESCE(NULLIF(TRIM(student.gender), ''), 'Unknown') AS gender,
    COALESCE(NULLIF(TRIM(student.region), ''), 'Unknown') AS region,
    COALESCE(NULLIF(TRIM(student.highest_education), ''), 'Unknown') AS highest_education,
    COALESCE(NULLIF(TRIM(student.imd_band), ''), 'Unknown') AS imd_band,
    COALESCE(NULLIF(TRIM(student.age_band), ''), 'Unknown') AS age_band,
    COALESCE(student.num_of_prev_attempts, 0) AS num_of_prev_attempts,
    COALESCE(student.studied_credits, 0) AS studied_credits,
    COALESCE(NULLIF(TRIM(student.disability), ''), 'Unknown') AS disability,
    COALESCE(NULLIF(TRIM(student.final_result), ''), 'Unknown') AS final_result,
    first_assessment.first_assessment_date,
    COALESCE(activity.clicks_14d, 0) AS clicks_14d,
    COALESCE(activity.active_days_14d, 0) AS active_days_14d,
    COALESCE(activity.content_types_14d, 0) AS content_types_14d,
    COALESCE(activity.clicks_total, 0) AS clicks_total,
    COALESCE(activity.weeks_active, 0) AS weeks_active,
    COALESCE(first_submission.submitted_first_assessment_14d, FALSE)
        AS submitted_first_assessment_14d,
    early_score.early_average_score,
    (
        COALESCE(activity.clicks_14d, 0) > 0
        AND COALESCE(first_submission.submitted_first_assessment_14d, FALSE)
    ) AS activated,
    COALESCE(activity.weeks_active, 0) >= 3 AS regular_learner,
    COALESCE(
        NULLIF(TRIM(student.final_result), '') IN ('Pass', 'Distinction'),
        FALSE
    ) AS completed,
    NULLIF(TRIM(student.final_result), '') = 'Withdrawn'
        OR NULLIF(TRIM(student.final_result), '') IS NULL AS churned
FROM raw_student_info AS student
LEFT JOIN registrations AS registration
    ON student.code_module = registration.code_module
    AND student.code_presentation = registration.code_presentation
    AND student.id_student = registration.id_student
LEFT JOIN raw_courses AS course
    ON student.code_module = course.code_module
    AND student.code_presentation = course.code_presentation
LEFT JOIN vle_activity AS activity
    ON student.code_module = activity.code_module
    AND student.code_presentation = activity.code_presentation
    AND student.id_student = activity.id_student
LEFT JOIN first_assessments AS first_assessment
    ON student.code_module = first_assessment.code_module
    AND student.code_presentation = first_assessment.code_presentation
LEFT JOIN first_submissions AS first_submission
    ON student.code_module = first_submission.code_module
    AND student.code_presentation = first_submission.code_presentation
    AND student.id_student = first_submission.id_student
LEFT JOIN early_scores AS early_score
    ON student.code_module = early_score.code_module
    AND student.code_presentation = early_score.code_presentation
    AND student.id_student = early_score.id_student;
