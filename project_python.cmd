@echo off
setlocal
set "PROJECT_PYTHON=%~dp0venv\Scripts\python.exe"
if not exist "%PROJECT_PYTHON%" set "PROJECT_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PROJECT_PYTHON%" (
    >&2 echo Project Python not found. See README for one-time setup.
    exit /b 1
)
if "%~1"=="" exit /b 0
"%PROJECT_PYTHON%" %*
exit /b %errorlevel%
