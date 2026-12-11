#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

if [ ! -f /opt/ros/jazzy/setup.bash ]; then
    echo "Error: ROS 2 Jazzy not found at /opt/ros/jazzy/setup.bash" >&2
    exit 1
fi

HRI_WS="${HRI_WS:-$HOME/hri_deployment}"
if [ ! -f "$HRI_WS/install/setup.bash" ]; then
    echo "Error: Built hri_deployment workspace not found at $HRI_WS/install/setup.bash" >&2
    exit 1
fi

set +u
source /opt/ros/jazzy/setup.bash
source "$HRI_WS/install/setup.bash"
set -u

if command -v bluetoothctl >/dev/null 2>&1; then
    bluetoothctl power on >/dev/null 2>&1 || true
fi

exec ros2 launch "$SCRIPT_DIR/waveformer_pi.launch.py" "$@"
