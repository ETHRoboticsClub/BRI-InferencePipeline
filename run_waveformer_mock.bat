@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at "%CD%\.venv\Scripts\python.exe"
    pause
    exit /b 1
)

if not exist "models\waveformer_pi5_compact_int8.onnx" (
    echo [ERROR] Compressed WaveFormer ONNX INT8 model not found at "%CD%\models\waveformer_pi5_compact_int8.onnx"
    pause
    exit /b 1
)

echo Stopping any stale MuJoCo Shadow Hand viewer on port 8080...
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*-m src.sim*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"

echo Starting MuJoCo Shadow Hand viewer on http://localhost:8080...
start "BRI Shadow Hand (MuJoCo)" /min .venv\Scripts\python.exe -m src.sim

timeout /t 2 /nobreak >nul
start "" "http://localhost:8080"

echo Starting WaveFormer Compact INT8 6-class Live Inference (Mock 6-Class Replay Mode)...
if exist "data\recordings\reactemg_6class_demo.npz" (
    .venv\Scripts\python.exe scripts\view_emg.py --mode mock --data data\recordings\reactemg_6class_demo.npz --weights models\waveformer_pi5_compact_int8.onnx %*
) else (
    .venv\Scripts\python.exe scripts\view_emg.py --mode mock --weights models\waveformer_pi5_compact_int8.onnx %*
)
set "EXIT_CODE=%ERRORLEVEL%"

powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*-m src.sim*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"

if not "%EXIT_CODE%"=="0" (
    echo Mock inference exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
