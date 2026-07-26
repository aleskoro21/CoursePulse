WITH filtered_students AS (
    SELECT *
    FROM student_course
    WHERE (? IS NULL OR code_module = ?)
        AND (? IS NULL OR code_presentation = ?)
),
steps AS (
    SELECT 1 AS position, 'registered' AS step, COUNT(*) AS students
    FROM filtered_students

    UNION ALL

    SELECT 2 AS position, 'vle_started' AS step, COUNT(*) AS students
    FROM filtered_students
    WHERE clicks_total > 0

    UNION ALL

    SELECT 3 AS position, 'first_assessment' AS step, COUNT(*) AS students
    FROM filtered_students
    WHERE clicks_total > 0
        AND submitted_first_assessment_14d

    UNION ALL

    SELECT 4 AS position, 'activated' AS step, COUNT(*) AS students
    FROM filtered_students
    WHERE activated

    UNION ALL

    SELECT 5 AS position, 'regular_learning' AS step, COUNT(*) AS students
    FROM filtered_students
    WHERE activated
        AND regular_learner

    UNION ALL

    SELECT 6 AS position, 'completed' AS step, COUNT(*) AS students
    FROM filtered_students
    WHERE activated
        AND regular_learner
        AND completed
)
SELECT step, position, students
FROM steps
ORDER BY position;
