SELECT
    {dimension} AS segment,
    COUNT(*) AS students,
    AVG(CASE WHEN activated THEN 1.0 ELSE 0.0 END) AS activation_rate,
    AVG(CASE WHEN completed THEN 1.0 ELSE 0.0 END) AS completion_rate,
    AVG(CASE WHEN churned THEN 1.0 ELSE 0.0 END) AS churn_rate
FROM student_course
WHERE (? IS NULL OR code_module = ?)
    AND (? IS NULL OR code_presentation = ?)
GROUP BY {dimension}
ORDER BY segment;
