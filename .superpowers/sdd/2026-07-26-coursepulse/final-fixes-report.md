# Final release fixes

Дата проверки: 2026-07-27.

## Исправлено

- При отсутствии DuckDB приложение собирает warehouse из `data/demo` без сети.
  Smoke-тест запускает приложение с пустыми путями базы и артефактов.
- `early_average_score` удалён из warehouse, модели, интерфейса и документации.
  Тест feature contract запрещает оценки и итоговые поля.
- Временной split работает только внутри одного курса. Для модели нужны минимум
  два потока, оба класса в train и test. ROC-AUC 0,5 для одно-классового test
  больше не подставляется.
- Демо содержит по одному потоку на курс, поэтому прогноз в нём недоступен.
  Интерфейс и README сообщают причину.
- Retention разделяет когорты по курсу, потоку и неделе первого действия.
  Пропущенные недели внутри наблюдаемого диапазона заполнены нулями.
- Шаг `first_assessment` означает сдачу первого задания когда-либо. Активация
  требует VLE и сдачу первого задания в дни 0-13.
- Валидация отклоняет неизвестный непустой `final_result`.
- Release check извлекает sdist и строит DuckDB из committed demo CSV в чистом
  каталоге.
- Публичный скриншот переснят после clean bootstrap и визуально проверен.

## Проверки

- `uv pip check`: 75 пакетов совместимы.
- `pytest -q`: 78 тестов прошли.
- `ruff check .`: passed.
- `ruff format --check .`: 37 файлов отформатированы.
- `mypy src`: 19 source files, ошибок нет.
- `scripts/check_public_repo.py`: passed.
- `uv build --sdist`: `coursepulse-0.1.0.tar.gz` собран.
- `scripts/check_release.py <sdist-dir>`: clean sdist bootstrap passed.
- Streamlit screenshot: `assets/dashboard.png`, 1440 × 1000, без traceback,
  локальных путей и student identifiers.

## Review round 2

- Model report и pipeline теперь хранят `code_module`. UI требует один курс,
  сверяет выбранный курс с обоими артефактами и отклоняет неоднозначный режим
  «Все курсы».
- Retention строит нулевые недели до определённого горизонта: от недели первого
  действия до конца `module_presentation_length`.
- Расчёт retention insight группирует по курсу, потоку и неделе когорты.
- `pytest -q`: 80 тестов прошли.
- Ruff check/format, mypy, public scanner и clean sdist release check: passed.
- Публичный скриншот остаётся актуальным: он показывает страницу «Обзор»,
  видимый контент которой в Round 2 не менялся.

## Review round 3

- Retention horizon считается от точного `first_activity_date`, а не от
  округлённой недели когорты. Граничный тест с длиной курса 10 дней и первым
  действием в день 6 допускает только week 0.
- `pytest -q`: 81 тест прошёл. Ruff, mypy, public scanner и clean sdist release
  check: passed.

## Review round 4

- Общий retention horizon когорты равен минимальному exact horizon её
  участников. При длине курса 10 дней и первых действиях в дни 0 и 6 одна
  когорта содержит только week 0, поэтому искусственные 50% на week 1 не
  публикуются.
- `pytest -q`: 82 теста прошли. Ruff, mypy, public scanner и clean sdist release
  check: passed.
