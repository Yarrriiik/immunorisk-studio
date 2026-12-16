@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "IMMUNORISK_WEB_DATA="
set "IMMUNORISK_USERS_DB="
if not exist ".venv\Scripts\python.exe" (
 call Установка.bat auto
 if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" start_demo.py %1
if errorlevel 1 goto fail
exit /b 0
:fail
echo Не удалось завершить операцию. См. инструкцию и сообщение выше.
if "%~1"=="" pause
exit /b 1
