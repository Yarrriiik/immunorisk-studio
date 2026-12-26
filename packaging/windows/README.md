# Локальная демонстрация в Windows

## Полная автономная сборка x64

Для передачи используйте готовый ZIP из output/windows. Распакуйте в короткий
путь и откройте «Запуск.bat». Для полной диагностики откройте «Проверка.bat».
Памятка входит в архив. Рабочие данные создаются в .web-runtime в новой папке.
Архив содержит обученные модели. Не размещайте его в публичном репозитории.

Для пересборки нужны рабочее окружение CPython 3.11 x64 с зависимостями
runtime-lock.txt и пакетами для чтения исходных таблиц, собранный frontend,
локальные проверенные модели stage5-final и подготовленные таблицы. Из корня:

```powershell
npm.cmd --prefix frontend run build
.venv/Scripts/python.exe run_web.py --check-full
.venv/Scripts/python.exe -m scripts.build_portable output/windows/Immunorisk-v1.zip
```

Выберите новое имя для каждой сборки. Скрипт создаёт одноимённый каталог в
.web-runtime, проверяет версии и контрольные суммы пакетов, соответствие
экспериментальных моделей и запускает диагностику встроенным интерпретатором.
Файл .sha256 рядом с ZIP предназначен для проверки целостности при копировании.
Контрольная сумма не подтверждает авторство сборки.

В комплекте 4 CatBoost и 4 экспериментальные модели. Исходные медицинские
строки не передаются. Для каждой версии сверяются числовые признаки модели
с 10 и более наблюдениями и ненулевым разбросом. Границы расширены наружу
на шаг до одной десятой размаха. Проверка может пропустить пограничные
отклонения. Это отмечается в результате и PDF. Сам прогноз рассчитывается
по прежним входным данным. Обновляйте сборку целиком.

## Базовая сборка из Git

Ниже приведён вариант с установкой Python и без экспериментальных моделей
и локальных таблиц. Для проверки полного комплекта он не подходит.

Эти файлы предназначены для отдельной копии веб-студии. Рабочая папка разработчика и её база для демонстрации не нужны.

## Подготовка копии

В корне репозитория откройте PowerShell. Нужны Git, Python 3.11 x64 с Python Launcher и Node.js 22.12+ или 24+. Команды создают новую папку во временном каталоге и копируют только файлы из коммита.

```powershell
$demo = Join-Path $env:TEMP ("Immunorisk-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $demo | Out-Null
git archive --format=zip -o "$demo/source.zip" HEAD -- src frontend artifacts demo_cases tests qa/tests scripts templates packaging/windows auth_service.py analysis_service.py form_generator.py ml_service.py report_generator.py run_web.py requirements.txt requirements-web.txt
if ($LASTEXITCODE) { throw "git archive failed" }
Expand-Archive -LiteralPath "$demo/source.zip" -DestinationPath "$demo/Prototype"
Set-Location "$demo/Prototype"
Copy-Item -Path packaging/windows/*.bat, packaging/windows/start_demo.py, packaging/windows/requirements-lock.txt -Destination .
npm.cmd --prefix frontend ci
if ($LASTEXITCODE) { throw "npm ci failed" }
npm.cmd --prefix frontend run build
if ($LASTEXITCODE) { throw "npm build failed" }
```

После сборки папка Prototype содержит готовый интерфейс. Для передачи копии исключите frontend/node_modules. Не передавайте локальное окружение .venv и рабочее хранилище .web-runtime.

## Запуск

В папке Prototype откройте «Установка.bat» и дождитесь проверки четырёх моделей. Для загрузки пакетов нужен интернет. Затем откройте «Запуск.bat». Программа выберет свободный локальный порт в диапазоне 8767-8777 и откроет браузер. Для остановки нажмите Ctrl+C в консоли.

[Протокол и контрольный пример](../../qa/RESULTS_2026-12-16.md)

## Проверка готового ZIP и восстановление

Из корня проекта в Windows, с установленными зависимостями тестов и Chrome:

```powershell
.venv/Scripts/python.exe -X utf8 qa/check_portable.py output/windows/Immunorisk-v1.zip
.venv/Scripts/python.exe -X utf8 -m scripts.backup_studio output/windows/Immunorisk-v1.zip
```

Первая команда проверяет ZIP и манифест, распаковывает в новую временную папку,
проверяет реакцию на повреждение справочника и запускает браузерные сценарии
через «Запуск.bat». Тестовые данные остаются во временной копии.

Вторая команда создаёт личный каталог Immunorisk-Backups в профиле Windows.
В нём хранятся полная история Git, копия ZIP, контрольные суммы и инструкция
PRIVATE.txt. Скрипт проверяет восстановление коммита в отдельном репозитории.
История может содержать конфиденциальные данные. Не передавайте этот каталог.
Копия на одном диске не защищает от поломки диска. Для независимого хранения
перенесите её на защищённый резервный носитель. Исходные медицинские таблицы,
локальная БД и несохранённые в Git правки отдельно не копируются.
