# Реестр когорт

Единственный источник конфигурации когорт — `src/cohorts/targets.py`. Все наборы данных, включая пока не готовые к обучению, должны быть зарегистрированы в `COHORTS`.

Активная когорта обязана задавать:

- стабильный `cohort`-slug;
- отображаемое имя `display_name`;
- `task`: `regression`, `classification` или `multiclass`;
- целевую колонку `target_col`;
- исключения `drop_cols` и, при необходимости, `drop_name_contains`;
- кандидаты категориальных признаков `cat_candidates`;
- минимальный размер выборки `min_rows`;
- минимальное число заполненных признаков во входной строке `min_present_features`.

Неготовая или справочная когорта регистрируется с `enabled=False` и обязательным `disabled_reason`. Она не попадает в `COHORT_TARGETS`, обучение и UI.

## Добавление когорты

1. Добавить Parquet-файл `data_parquet/<cohort>.parquet`.
2. Сначала зарегистрировать когорту отключённой и зафиксировать причину.
3. Согласовать клиническую задачу, target и признаки утечки.
4. Заполнить контракт, включить `enabled=True` и запустить `python -m src.pipeline.train_all`.
5. Сгенерировать шаблоны: `python -m scripts.make_templates`.
6. Выполнить `python -m scripts.check_project --predict` и `python -m pytest -q`.

`validate_cohort_registry()` выполняется при импорте и блокирует запуск при неполном контракте.
