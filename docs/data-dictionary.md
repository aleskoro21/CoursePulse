# Словарь данных CoursePulse

Типы ниже получены через `DESCRIBE` после сборки демонстрационной базы DuckDB.
`read_csv_auto` выводит типы из конкретных CSV, поэтому на полном OULAD тип
пустого или смешанного исходного столбца может отличаться. Относительные даты
семантически измеряются в днях от начала запуска курса.

В столбце "Модель" значение "признак" означает прямой вход логистической
регрессии. Поле `code_presentation` используется только для временного
разделения, а `churned` только как целевая переменная.

## `student_course`

Гранулярность:
`code_module + code_presentation + id_student`.

| Поле | Тип DuckDB | Источник или расчёт | Модель |
| --- | --- | --- | --- |
| `code_module` | `VARCHAR` | `studentInfo.code_module` | нет |
| `code_presentation` | `VARCHAR` | `studentInfo.code_presentation` | только split |
| `id_student` | `BIGINT` | `studentInfo.id_student` | нет |
| `date_registration` | `BIGINT` | минимум `studentRegistration.date_registration` | нет |
| `date_unregistration` | `VARCHAR` в demo | максимум `studentRegistration.date_unregistration` | нет, будущее |
| `module_presentation_length` | `BIGINT` | `courses.module_presentation_length` | нет |
| `gender` | `VARCHAR` | `studentInfo.gender`, пустое заменяется на `Unknown` | нет |
| `region` | `VARCHAR` | `studentInfo.region`, пустое заменяется на `Unknown` | нет |
| `highest_education` | `VARCHAR` | `studentInfo.highest_education`, пустое заменяется на `Unknown` | признак |
| `imd_band` | `VARCHAR` | `studentInfo.imd_band`, пустое заменяется на `Unknown` | признак |
| `age_band` | `VARCHAR` | `studentInfo.age_band`, пустое заменяется на `Unknown` | признак |
| `num_of_prev_attempts` | `BIGINT` | `studentInfo.num_of_prev_attempts`, пропуск заменяется на 0 | признак |
| `studied_credits` | `BIGINT` | `studentInfo.studied_credits`, пропуск заменяется на 0 | признак |
| `disability` | `VARCHAR` | `studentInfo.disability`, пустое заменяется на `Unknown` | признак |
| `final_result` | `VARCHAR` | `studentInfo.final_result`, пустое заменяется на `Unknown` | нет, будущее |
| `first_assessment_date` | `BIGINT` | дата первого по расписанию задания из `assessments` | нет |
| `clicks_14d` | `HUGEINT` | сумма `studentVle.sum_click` для дней 0-13 | признак |
| `active_days_14d` | `BIGINT` | число разных дней активности VLE в днях 0-13 | признак |
| `content_types_14d` | `BIGINT` | число типов материалов `vle.activity_type` в днях 0-13 | признак |
| `clicks_total` | `HUGEINT` | сумма `studentVle.sum_click` за всё наблюдение | нет, будущее |
| `weeks_active` | `BIGINT` | число разных недель с VLE начиная с дня 0 | нет, будущее |
| `submitted_first_assessment_14d` | `BOOLEAN` | первое по расписанию задание отправлено в дни 0-13 | признак |
| `submitted_first_assessment` | `BOOLEAN` | первое по расписанию задание когда-либо отправлено | нет, воронка |
| `activated` | `BOOLEAN` | `clicks_14d > 0` и ранняя отправка первого задания | нет, производное |
| `regular_learner` | `BOOLEAN` | `weeks_active >= 3` | нет, будущее |
| `completed` | `BOOLEAN` | `final_result` равен `Pass` или `Distinction` | нет, будущее |
| `churned` | `BOOLEAN` | `final_result` равен `Withdrawn` или отсутствует | только цель |

## `weekly_activity`

Гранулярность:
`code_module + code_presentation + id_student + cohort_week`.

| Поле | Тип DuckDB | Источник или расчёт | Модель |
| --- | --- | --- | --- |
| `code_module` | `VARCHAR` | `studentVle.code_module` | нет |
| `code_presentation` | `VARCHAR` | `studentVle.code_presentation` | нет |
| `id_student` | `BIGINT` | `studentVle.id_student` | нет |
| `first_activity_date` | `BIGINT` | минимальный `studentVle.date` для студента в запуске | нет |
| `cohort_week` | `INTEGER` | `floor((date - first_activity_date) / 7)` | нет |
| `clicks` | `HUGEINT` | сумма `studentVle.sum_click` за неделю | нет |
| `active_days` | `BIGINT` | число разных `studentVle.date` за неделю | нет |

`weekly_activity` используется для удержания. Модель читает утверждённый список
полей только из `student_course`.
