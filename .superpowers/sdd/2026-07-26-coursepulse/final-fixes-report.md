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
