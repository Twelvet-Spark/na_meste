@echo off
setlocal
cd /d "%~dp0" || exit /b 1
py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 goto :python_launcher
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=%~dp0venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  >&2 echo Python 3.12 x64 is required. Install it, reopen the terminal, and retry.
  >&2 echo winget install --id Python.Python.3.12 -e
  exit /b 1
)
"%PYTHON%" -I tools\deploy_bootstrap.py --root "%~dp0." install %*
exit /b %ERRORLEVEL%

:python_launcher
py -3.12 -I tools\deploy_bootstrap.py --root "%~dp0." install %*
exit /b %ERRORLEVEL%
