@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at "%CD%\.venv\Scripts\python.exe"
    pause
    exit /b 1
)

if not exist "models\best_model.pt" (
    echo [ERROR] Trained WaveFormer weights not found at "%CD%\models\best_model.pt"
    pause
    exit /b 1
)

echo Stopping any stale MuJoCo Shadow Hand viewer on port 8080...
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*-m src.sim*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"

echo Starting MuJoCo Shadow Hand viewer on http://localhost:8080...
start "BRI Shadow Hand (MuJoCo)" /min .venv\Scripts\python.exe -m src.sim

timeout /t 2 /nobreak >nul
start "" "http://localhost:8080"

echo Starting WaveFormer 6-class Live Inference (Mock 6-Class Replay Mode)...
if exist "data\recordings\reactemg_6class_demo.npz" (
    .venv\Scripts\python.exe scripts\view_emg.py --mode mock --data data\recordings\reactemg_6class_demo.npz --weights models\best_model.pt
) else (
    .venv\Scripts\python.exe scripts\view_emg.py --mode mock --weights models\best_model.pt
)
set "EXIT_CODE=%ERRORLEVEL%"

powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*-m src.sim*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"

if not "%EXIT_CODE%"=="0" (
    echo Mock inference exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
