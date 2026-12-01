@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if "%1"=="" goto start
if /i not "%~1"=="probe" goto usage
if "%~2"=="" goto usage
if not "%3"=="" goto usage
call project_python.cmd -m app.ai.face_probe %2
exit /b %errorlevel%

:start
echo Starting PALEVO...
call project_python.cmd main.py
exit /b %errorlevel%

:usage
>&2 echo Usage: start_server.bat [probe CAMERA_ID]
exit /b 2
