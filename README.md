# Immunorisk Studio

Immunorisk Studio — учебная система для обучения моделей по медицинским когортам и последующего инференса через единый контракт артефактов: `model.cbm + meta.json + metrics.json`.

Проект уже включает:

- ML pipeline для подготовки и обучения;
- Streamlit-приложение для демонстрации и ручного ввода;
- CLI-инференс;
- шаблоны и demo-кейсы для защиты/показа проекта.

## Что показывать на демонстрации

Если нужно быстро показать проект на защите, оптимальный сценарий такой:

1. Запустить Streamlit: `.\.venv\Scripts\python.exe -m streamlit run immunorisk_app.py`.
2. Войти или зарегистрировать тестового пользователя.
3. Выбрать когорту в sidebar.
4. Открыть `Библиотека примеров` и загрузить `Минимальный` или `Расширенный` кейс.
5. Показать:
   - заполнение минимального профиля;
   - дополнительные параметры;
   - автосохранение и ручной черновик;
   - экспорт текущего ввода в `JSON/CSV`;
   - финальный прогноз.

Для быстрого показа без ручного ввода используйте готовые файлы из `demo_cases/`.

## Структура репозитория

- `data_raw/` — исходные данные (как есть).
- `data_parquet/` — датасеты по когортам в формате Parquet (`<cohort>.parquet`).
- `demo_cases/` — готовые учебные JSON-кейсы для демонстрации UI и инференса.
- `src/cohorts/targets.py` — конфиги когорт: task/target/drop_cols/cat_candidates.
- `analysis_service.py` — бизнес-операция анализа и полный контракт записи истории.
- `src/pipeline/train_all.py` — обучение “одной кнопкой” по всем когортам из `COHORT_TARGETS`.
- `src/pipeline/feature_cleaning.py` — фильтрация/санитайз признаков + отчётность по причинам дропа.
- `src/predict.py` — инференс: загрузка артефактов, выравнивание фич, predict для regression/binary/multiclass.
- `src/predict_cli.py` — CLI для прогона инференса без UI.
- `scripts/make_templates.py` — генерация шаблонов входов и подсказок (help) для каждой когорты.
- `artifacts/<cohort>/` — выход обучения: `model.cbm`, `meta.json`, `metrics.json`.
- `reports/` — `train_summary.csv`, `cohort_status.csv`, `features_<cohort>.csv` и результаты smoke/retraining-проверок.
- `drafts/` — локальные ручные черновики и автосохранения Streamlit-приложения. Каталог не должен коммититься.

## Получение проекта на новый компьютер

Для запуска нужны Windows 10/11, 64-битный Python 3.11 и доступ к интернету
на время скачивания проекта и зависимостей. Удобнее также установить Git.

Репозиторий проекта:
[`Yarrriiik/immunorisk-studio`](https://github.com/Yarrriiik/immunorisk-studio).

Вариант с Git (PowerShell):

```powershell
git clone https://github.com/Yarrriiik/immunorisk-studio.git
cd immunorisk-studio
```

Если Git не установлен, на странице репозитория выберите
`Code -> Download ZIP`, распакуйте архив и откройте PowerShell в распакованной
папке. Исходный код, готовые артефакты моделей, шаблоны, демонстрационные кейсы
и используемые проектом наборы данных входят в репозиторий — скачивать их по
отдельности не требуется.

Локальная база пользователей, история и черновики в репозиторий не входят.
Они создаются на компьютере пользователя при работе приложения. Перед
публикацией новых медицинских данных необходимо убедиться, что они обезличены
и разрешены к распространению.

## Установка окружения

Проверенная среда: Python 3.11.9. Версии прямых зависимостей зафиксированы в `requirements.txt`.

В проекте есть минимальный `requirements.txt` для локального запуска.

Пример установки через venv.

PowerShell (активация не требуется, поэтому команда работает и при запрете
выполнения `Activate.ps1`):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Command Prompt (`cmd.exe`):

```cmd
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -U pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux/macOS:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -r requirements.txt
```

Во всех командах запуска также можно явно использовать интерпретатор окружения
вместо `python`. Это гарантирует, что зависимости и проверки выполняются именно
в созданном venv.

Если планируется чтение Excel и стабильная работа с Parquet, обычно также нужны `openpyxl` и `pyarrow` (или другой engine для `pandas.read_parquet`).

## Проверка и запуск на Windows

После установки зависимостей выполните из корня проекта:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.check_project --predict
```

Ожидаемый результат для текущей версии: `21 passed`, статус системной проверки
`ok`, четыре активные когорты без ошибок.

Запуск приложения:

```powershell
.\.venv\Scripts\python.exe -m streamlit run immunorisk_app.py
```

Если нужен администраторский сброс пароля, задайте секрет перед запуском.

PowerShell:

```powershell
$env:IMMUNORISK_ADMIN_RESET_CODE="demo-reset-code"
.\.venv\Scripts\python.exe -m streamlit run immunorisk_app.py
```

## Локальные данные и безопасность

- Пользовательская база хранится локально в `users_db.local.json` и не должна коммититься в репозиторий.
- Для администраторского сброса пароля задайте переменную окружения `IMMUNORISK_ADMIN_RESET_CODE`.
- При необходимости путь к локальной базе пользователей можно переопределить через `IMMUNORISK_USERS_DB`.
- Автосохранения и ручные черновики хранятся локально в `drafts/`.

## Обучение моделей

1) Подготовьте Parquet-файлы в `data_parquet/` в формате:
- `data_parquet/sepsis.parquet`
- `data_parquet/peritonitis.parquet`
- `data_parquet/ihd.parquet`
- `data_parquet/il2_postcovid.parquet`

2) Запустите обучение:

```powershell
.\.venv\Scripts\python.exe -m src.pipeline.train_all
```

После выполнения появятся:
- `artifacts/<cohort>/model.cbm`, `meta.json`, `metrics.json`.
- `reports/train_summary.csv` (сводка обучения) и `reports/features_<cohort>.csv` (отчёт по фичам).

Для безопасного переобучения без немедленной замены рабочих моделей используйте кандидатный контур:

```powershell
.\.venv\Scripts\python.exe -m scripts.retrain_models --candidate-root drafts/retrain_candidate
.\.venv\Scripts\python.exe -m scripts.retrain_models --candidate-root drafts/retrain_candidate --reuse-candidate --promote
```

Вторая команда доступна только после прохождения metric gate. Перед продвижением создаётся резервная копия действующих артефактов. Изменение feature-контракта требует отдельного флага `--allow-feature-contract-change <cohort>`.

## Шаблоны входных данных (для демо и Streamlit)

Сгенерируйте шаблоны:

```powershell
.\.venv\Scripts\python.exe -m scripts.make_templates
```

Скрипт создаст в `templates/`:
- `<cohort>_template.csv` — “пустой” шаблон с 1 строкой (чтобы файл не был пустым).
- `<cohort>_example.csv` — пример-заглушку для быстрого end-to-end прогона.
- `<cohort>_help.md` — подсказку с топ‑20 самых заполненных признаков (на базе `reports/features_<cohort>.csv`).

## Demo-кейсы

В `demo_cases/` лежат готовые JSON-файлы:

- `sepsis_minimal.json`, `sepsis_extended.json`
- `peritonitis_minimal.json`, `peritonitis_extended.json`
- `ihd_minimal.json`, `ihd_extended.json`
- `il2_postcovid_minimal.json`, `il2_postcovid_extended.json`

Эти кейсы подходят для:

- загрузки в Streamlit через режим `Файл`;
- вставки в режим `JSON`;
- демонстрации минимального и расширенного ручного профиля.

## Инференс (CLI, без UI)

Пример прогона для IHD:

```powershell
.\.venv\Scripts\python.exe -m src.predict_cli --cohort ihd --input templates/ihd_example.csv
```

CLI загружает артефакты из `artifacts/<cohort>/`, выравнивает вход под `meta.json["features"]` и печатает результат предсказания.

Поддерживаются CSV, XLSX и JSON. Результат можно сохранить в файл:

```powershell
.\.venv\Scripts\python.exe -m src.predict_cli --cohort sepsis --input demo_cases/sepsis_minimal.json --output result.json
```

Флаг `--strict-missing` завершает команду ошибкой, если отсутствует хотя бы одна колонка модели. Без флага пропущенные колонки заполняются `NaN`, а сведения о качестве входа возвращаются в `input_quality`.

Для binary-задач дополнительно используется порог `best_thr`, сохранённый в `metrics.json`.

Если нужно быстро проверить уже готовые артефакты, можно взять поля из `demo_cases/*.json` и перенести их в CSV или воспользоваться `templates/*_example.csv`.

## Инференс (API для приложения)

Основная точка входа для UI:

- `predict_df(cohort, df_raw) -> dict` в `src/predict.py`.
- `missing_columns_for_cohort(cohort, df_raw) -> list[str]` — чтобы подсветить недостающие поля в форме/файле.

Контракт результата:
- Regression: `{ "pred": [...] }`.
- Binary: `{ "proba": [...], "pred": [...], "best_thr": ... }`.
- Multiclass: `{ "pred": [...], "top3": [...], "proba": ... }`.

## Как добавить новую когорту

Подробный безопасный порядок описан в [`docs/COHORTS.md`](docs/COHORTS.md). Формат артефактов и совместимость версий — в [`docs/ARTIFACT_CONTRACT.md`](docs/ARTIFACT_CONTRACT.md).

Предметные основания, методические ориентиры и ограничения клинического применения описаны в [`docs/DOMAIN_REVIEW.md`](docs/DOMAIN_REVIEW.md).

## Автоматические проверки

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.check_project --predict
```

Первая команда запускает модульные и интеграционные тесты контрактов. Вторая проверяет реестр, наличие и загрузку артефактов, совпадение шаблонов с `meta.features`, отчёты признаков и smoke-инференс. Машиночитаемый результат сохраняется в `reports/system_check.json`.

## История и экспорт

Новые записи истории используют схему версии 2 и сохраняют исходный ввод, когорту/код модели, полный результат, UTC-время и пользователя. Старые записи нормализуются при чтении. CSV-экспорт содержит вложенные входные данные и прогноз как JSON-поля; результат отдельного анализа доступен в JSON из UI.

## Статус UI (Streamlit)

Текущий UI уже поддерживает:

- аутентификацию пользователей;
- выбор когорты;
- режимы ввода `Форма / Текст / JSON / Файл`;
- минимальные и расширенные примеры;
- библиотеку примеров пациентов;
- ручные черновики и автосохранение;
- экспорт текущего ввода в `JSON/CSV`;
- историю анализов;
- вывод прогноза и базовых метрик модели.

Это всё ещё учебный MVP, а не production-медицинская система, но для курсового проекта приложение уже готово к демонстрации end-to-end.

Прогнозы не являются медицинским изделием или клинической рекомендацией. До реального применения необходимы внешняя валидация, контроль смещения данных, клиническая интерпретация и регламент защиты персональных данных.
