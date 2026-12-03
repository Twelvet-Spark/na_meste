@echo off
setlocal
rem PALEVO — single-owner watchdog; maintenance requires stopping it first.
rem Bounded logs are in data\app_run.log; startup/configuration errors stop it.
cd /d "%~dp0" || exit /b 1
if not "%1"=="" exit /b 2
set "PYTHON=%~dp0.venv\Scripts\python.exe"
set "PYTHON_ARGS="
if exist "%PYTHON%" goto start
set "PYTHON=%~dp0venv\Scripts\python.exe"
if exist "%PYTHON%" goto start
if not exist "%~dp0data\deployment\runtime.json" goto missing
where py >nul 2>&1
if errorlevel 1 goto missing
set "PYTHON=py"
set "PYTHON_ARGS=-3.12"

:start
"%PYTHON%" %PYTHON_ARGS% "%~dp0tools\server_launcher.py" watch
exit /b %ERRORLEVEL%

:missing
>&2 echo INSTALLATION_RUNTIME_MISSING
exit /b 1
