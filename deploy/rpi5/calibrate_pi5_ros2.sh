#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

HRI_WS="${HRI_WS:-$HOME/hri_deployment}"
set +u
source /opt/ros/jazzy/setup.bash
source "$HRI_WS/install/setup.bash"
set -u

exec /usr/bin/python3 "$SCRIPT_DIR/scripts/run_pi5_ros2_calibration.py" "$@"
