@echo off
chcp 65001 >nul
setlocal
set "PROJECT_DIR=%~dp0"
cd /d "%PROJECT_DIR%"

set "PYTHON_EXE=%PROJECT_DIR%.venv-windows\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
  where py >nul 2>nul
  if not errorlevel 1 (set "PYTHON_EXE=py -3") else (set "PYTHON_EXE=python")
)

%PYTHON_EXE% -B scripts\dashboard_control.py stop
if errorlevel 1 pause
endlocal
