#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -x ".venv/Scripts/python.exe" ]; then
    PYTHON=".venv/Scripts/python.exe"
elif [ -x ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
else
    echo "Error: Virtual environment not found at .venv" >&2
    exit 1
fi

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    "$PYTHON" scripts/run_pipeline.py --help
    exit 0
fi

SIM_PID=""
VIS_PID=""
cleanup() {
    if [ -n "$VIS_PID" ]; then
        kill "$VIS_PID" 2>/dev/null || true
    fi
    if [ -n "$SIM_PID" ]; then
        kill "$SIM_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

open_browser() {
    if command -v cmd.exe >/dev/null 2>&1; then
        cmd.exe //c start "" "http://localhost:8080" >/dev/null 2>&1 || true
    elif command -v start >/dev/null 2>&1; then
        start http://localhost:8080 || true
    elif command -v xdg-open >/dev/null 2>&1; then
        xdg-open http://localhost:8080 >/dev/null 2>&1 || true
    elif command -v open >/dev/null 2>&1; then
        open http://localhost:8080 || true
    fi
}

echo "Starting MuJoCo Shadow Hand simulator on http://localhost:8080..."
"$PYTHON" -m src.sim &
SIM_PID=$!

sleep 2
open_browser

if [ $# -eq 0 ]; then
    echo "Launching WaveFormer live monitor HUD and BLE inference controller..."
    "$PYTHON" scripts/view_emg.py --mode ble --no-udp &
    VIS_PID=$!
    "$PYTHON" scripts/run_pipeline.py --mode ble --log-latency
else
    "$PYTHON" scripts/run_pipeline.py "$@"
fi
