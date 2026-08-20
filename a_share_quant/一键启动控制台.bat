@echo off
chcp 65001 >nul
setlocal

set "PROJECT_DIR=%~dp0"
set "PORT=8770"
cd /d "%PROJECT_DIR%"

set "PYTHON_EXE=%PROJECT_DIR%.venv-windows\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
  where py >nul 2>nul
  if not errorlevel 1 (
    set "PYTHON_EXE=py -3"
  ) else (
    set "PYTHON_EXE=python"
  )
)

echo 正在以纯 CPU 模式启动星枢量化...
%PYTHON_EXE% -B scripts\dashboard_control.py start --port %PORT%
if errorlevel 1 (
  echo.
  echo 启动失败。请先运行“安装Windows环境.bat”，或查看 data\logs\dashboard_service.error.log
  pause
  exit /b 1
)

endlocal
