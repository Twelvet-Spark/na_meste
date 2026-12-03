@echo off
setlocal
chcp 65001 >nul
rem Установка в один шаг: .venv, библиотеки, FFmpeg, модели, .env.
rem Использование: install.bat [cpu|nvidia]. Без аргумента NVIDIA определяется автоматически.
cd /d "%~dp0" || exit /b 1
py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 goto install
echo Python 3.12 не найден, устанавливаю через winget...
winget install --id Python.Python.3.12 -e --accept-package-agreements --accept-source-agreements
py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 goto install
echo Не удалось установить Python 3.12. Установите его с python.org и запустите install.bat снова.
pause
exit /b 1

:install
py -3.12 -I tools\install.py %*
set "EXIT_CODE=%ERRORLEVEL%"
pause
exit /b %EXIT_CODE%
