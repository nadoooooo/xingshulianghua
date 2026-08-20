@echo off
chcp 65001 >nul
setlocal
set "PROJECT_DIR=%~dp0"
cd /d "%PROJECT_DIR%"

where py >nul 2>nul
if errorlevel 1 (
  echo 未找到 Python。请先安装 64 位 Python 3.11 或 3.12，并勾选 Add Python to PATH。
  pause
  exit /b 1
)

if not exist ".venv-windows\Scripts\python.exe" (
  echo 正在创建 Windows 专用虚拟环境...
  py -3 -m venv .venv-windows
  if errorlevel 1 goto :failed
)

echo 正在安装纯 CPU 依赖，这一步可能需要几分钟...
.venv-windows\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :failed
.venv-windows\Scripts\python.exe -m pip install -e . pytest vnpy==4.4.0 vnpy_okx==2026.6.10
if errorlevel 1 goto :failed

echo.
echo Windows 环境安装完成。现在可以双击“一键启动控制台.bat”。
pause
exit /b 0

:failed
echo.
echo 安装失败，请检查网络和上面的错误信息。
pause
exit /b 1
