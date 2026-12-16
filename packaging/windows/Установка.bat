@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "IMMUNORISK_WEB_DATA="
set "IMMUNORISK_USERS_DB="
py -3.11 -c "import struct,sys;sys.exit(struct.calcsize('P')!=8)" >nul 2>&1
if errorlevel 1 (
 echo Установите Python 3.11 x64 с компонентом Python Launcher.
 goto fail
)
echo Создание локального окружения...
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements-lock.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto fail
".venv\Scripts\python.exe" run_web.py --check
if errorlevel 1 goto fail
echo Готово. Запустите файл Запуск.bat
if "%~1"=="" pause
exit /b 0
:fail
echo Не удалось завершить операцию. См. инструкцию и сообщение выше.
if "%~1"=="" pause
exit /b 1
