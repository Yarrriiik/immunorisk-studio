# Локальная демонстрация в Windows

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
