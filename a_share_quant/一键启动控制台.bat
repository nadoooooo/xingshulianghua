@echo off
chcp 65001 >nul
setlocal

set "PROJECT_DIR=%~dp0"
set "PORT=8770"
set "URL=http://127.0.0.1:%PORT%"

cd /d "%PROJECT_DIR%"

echo 正在启动星枢量化服务...
start "星枢量化服务" cmd /k "python -B scripts\dashboard_server.py %PORT%"
timeout /t 2 /nobreak >nul

echo 正在打开星枢量化：%URL%
start "" "%URL%"

endlocal
