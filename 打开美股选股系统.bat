@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"

set "PY_EXE=python"
if exist "E:\s\p\python.exe" set "PY_EXE=E:\s\p\python.exe"

echo [1/3] 正在同步云端最新三策略赛马数据...
if exist "C:\Program Files\Git\cmd\git.exe" (
    "C:\Program Files\Git\cmd\git.exe" fetch origin main >nul 2>&1
    "C:\Program Files\Git\cmd\git.exe" checkout origin/main -- data/arena/ data/screener/raw/ >nul 2>&1
    "C:\Program Files\Git\cmd\git.exe" pull --ff-only origin main >nul 2>&1
)

echo [2/3] 正在启动美股选股与模拟盘监控服务 (8501)...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8501 " ^| findstr "LISTENING"') do (
    taskkill /PID %%a /F >nul 2>&1
)
start "US_Stock_Screener_8501" /MIN "%PY_EXE%" "%~dp0src\mu_quant\dashboard\server.py"

echo [3/3] 等待服务就绪并打开网页...
timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:8501/arena"
