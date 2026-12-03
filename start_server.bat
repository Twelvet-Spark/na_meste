@echo off
setlocal
rem PALEVO — foreground server or camera probe in the selected runtime.
cd /d "%~dp0" || exit /b 1
if "%1"=="" goto interpreter
if /i not "%~1"=="probe" goto usage
if "%~2"=="" goto usage
if not "%3"=="" goto usage
:interpreter
set "PYTHON=%~dp0.venv\Scripts\python.exe"
set "PYTHON_ARGS="
if exist "%PYTHON%" goto dispatch
set "PYTHON=%~dp0venv\Scripts\python.exe"
if exist "%PYTHON%" goto dispatch
if not exist "%~dp0data\deployment\runtime.json" goto missing
where py >nul 2>&1
if errorlevel 1 goto missing
set "PYTHON=py"
set "PYTHON_ARGS=-3.12"

:dispatch
if "%1"=="" goto start
"%PYTHON%" %PYTHON_ARGS% "%~dp0tools\server_launcher.py" probe "%~2"
exit /b %ERRORLEVEL%

:start
"%PYTHON%" %PYTHON_ARGS% "%~dp0tools\server_launcher.py" start
set "EXIT_CODE=%ERRORLEVEL%"
pause
exit /b %EXIT_CODE%

:missing
>&2 echo INSTALLATION_RUNTIME_MISSING
if "%1"=="" pause
exit /b 1

:usage
>&2 echo Usage: start_server.bat [probe CAMERA_ID]
exit /b 2
