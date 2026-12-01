@echo off
setlocal
rem PALEVO — запуск сервера. Использовать этот файл, а не "python main.py":
rem системный Python не имеет зависимостей проекта (uvicorn и т.д.),
rem они установлены в venv.
cd /d "%~dp0" || exit /b 1
if "%1"=="" goto interpreter
if /i not "%~1"=="probe" goto usage
if "%~2"=="" goto usage
if not "%3"=="" goto usage
:interpreter
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=%~dp0venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo Ошибка: Python venv не найден. Ожидался .venv или venv в папке проекта.
  if "%1"=="" pause
  exit /b 1
)
if "%1"=="" goto start
"%PYTHON%" -m app.ai.face_probe %2
exit /b %ERRORLEVEL%

:start
echo Запуск PALEVO...
"%PYTHON%" main.py
set "EXIT_CODE=%ERRORLEVEL%"
pause
exit /b %EXIT_CODE%

:usage
>&2 echo Usage: start_server.bat [probe CAMERA_ID]
exit /b 2
