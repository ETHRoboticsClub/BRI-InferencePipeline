@echo off
setlocal
cd /d "%~dp0..\.."

set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"

echo ===========================================================================
echo   BRI MuJoCo Shadow Hand Viewer (Laptop UDP Receiver :5005)
echo ===========================================================================
echo   Listening on 0.0.0.0:5005 for 20-float UDP packets from Raspberry Pi 5.
echo   Expected Windows Mobile Hotspot IP: 192.168.137.1
echo   Viewer UI: http://localhost:8080
echo.
echo   If packets from 192.168.137.236 do not arrive, run in Admin PowerShell:
echo     New-NetFirewallRule -DisplayName "BRI Shadow Hand UDP 5005" -Direction Inbound -Protocol UDP -LocalPort 5005 -Action Allow
echo ===========================================================================
echo.

start "" "http://localhost:8080"
"%PYTHON%" -m src.sim
