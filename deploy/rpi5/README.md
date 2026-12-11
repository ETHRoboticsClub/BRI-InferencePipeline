# Raspberry Pi 5 Edge Inference + Laptop Shadow Hand Deployment

Split architecture keeping the **Raspberry Pi 5 (4 GB)** completely headless and minimal (only `numpy`, `onnxruntime`, `bleak`, `pyyaml` — zero `torch`, zero `scipy`, zero GUI/MuJoCo) while running the **MuJoCo Shadow Hand viewer** on the Windows laptop over the Windows Mobile Hotspot (`192.168.137.0/24`).

```text
+---------------+    BLE 200 Hz (raw int8)    +----------------------------------+
|  Myo Armband  | --------------------------> |         Raspberry Pi 5           |
| DC:9C:FE:88:  |                             |  WaveFormer Small-Compact INT8   |
|     60:AC     |                             |  ONNX Runtime + Pre-backbone     |
+---------------+                             |  Rest short-circuit (~1.1 MB)    |
                                              +----------------------------------+
                                                               |
                                           UDP :5005 (80B <20f> + calib_status JSON)
                                           Wi-Fi Hotspot: 192.168.137.236 -> 192.168.137.1
                                                               v
                                              +----------------------------------+
                                              |         Windows Laptop           |
                                              |  python -m src.sim (MuJoCo +     |
                                              |  http://localhost:8080 viewer)   |
                                              +----------------------------------+
```

## 1. Windows Laptop Setup (Shadow Hand Receiver)

1. Turn on **Windows Mobile Hotspot** so the Pi 5 connects (`192.168.137.236`, gateway/laptop `192.168.137.1`).
2. Allow inbound UDP port `5005` in Windows Firewall (run once in an elevated PowerShell):

```powershell
New-NetFirewallRule -DisplayName "BRI Shadow Hand UDP 5005" -Direction Inbound -Protocol UDP -LocalPort 5005 -Action Allow
```

3. Start the Shadow Hand viewer on the laptop:

```cmd
deploy\rpi5\run_laptop_shadowhand.bat
```

Or directly from the repo root:

```powershell
.venv\Scripts\python.exe -m src.sim
```

Open `http://localhost:8080` in Chrome/Edge.

## 2. Raspberry Pi 5 OS Prerequisites & One-Command Deploy

On a minimal Ubuntu Server `aarch64` Raspberry Pi 5 image (without desktop packages), ensure BlueZ and Python `venv` are installed once:

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends bluez python3.12-venv
sudo systemctl enable --now bluetooth
sudo usermod -aG bluetooth bri_rpi
```

Then deploy from the `BRI-InferencePipeline` root on the laptop (packages only the minimal 23-file, `~677 KB` compressed / `1.1 MB` raw subset and installs `requirements-pi5.txt` in `~/bri_edge/.venv` — `155 MB` total on disk, zero `torch`/`scipy`):

```powershell
.venv\Scripts\python.exe deploy/rpi5/deploy_to_pi.py --pi-host 192.168.137.236 --user bri_rpi --setup-venv --benchmark --check-ble
```

## 3. Measured Raspberry Pi 5 Performance (`BRI-RaspberryPi`, 4x Cortex-A76 @ 2.4 GHz, Ubuntu 24.04 `aarch64`)

Measured offline (`--benchmark 200`, `waveformer_pi5_compact_int8.onnx`, window `100x8`, `torch=False`, `scipy=False`):

| ORT Threads | Active Mean | Active p50 | Active p95 | Active Max | Mixed Mean (66.5% Rest Skip) | Mixed p50 | Process RSS |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `3.29 ms` | `3.28 ms` | `3.32 ms` | `3.45 ms` | `1.33 ms` | `0.37 ms` | `76.7 MB` |
| `2` | `2.85 ms` | `2.83 ms` | `2.93 ms` | `5.01 ms` | `1.19 ms` | `0.38 ms` | `76.7 MB` |
| **`4` (default)** | **`2.60 ms`** | **`2.56 ms`** | **`2.77 ms`** | **`3.17 ms`** | **`1.10 ms`** | **`0.38 ms`** | **`76.9 MB`** |

Live 2-second mock stream (`10.0 Hz`, `192.168.137.236` -> `192.168.137.1:5005`): `21/21` valid 80-byte UDP packets received (`3.07 ms` mean compute, `3.18 ms` mean transport, `0` dropped, `78.3 MB` RSS).

## 4. Running Live Myo BLE -> ONNX INT8 -> Shadow Hand on the Pi 5

SSH into the Pi 5:

```bash
ssh bri_rpi@192.168.137.236
cd ~/bri_edge
./run_pi5.sh
```

Useful flags forwarded by `run_pi5.sh`:
- `--calibrate` — Run guided 6-class user calibration (`Relax`, `Open`, `Close`, `Wave-In`, `Wave-Out`, `Pinch`) before streaming, pushing live prompts to the laptop Shadow Hand browser UI and saving `models/waveformer_calib_d128_w100.json`.
- `--mac auto` — Scan by Myo service UUID/name instead of the fixed MAC in `src/params.yaml`.
- `--rate 20` — Run at `20 Hz` (`step=10`) instead of `10 Hz` (`step=20`).
- `--mode mock --duration 10 --log-latency` — Test UDP streaming to the laptop without the physical Myo armband.
- `--benchmark 200 --no-udp` — Benchmark active/mixed inference latency and RSS memory cleanly offline.

## 5. Remote Calibration from the Laptop UI

Once packets flow from `192.168.137.236` to `192.168.137.1:5005`, clicking **Calibrate Myo (6-Class / Open -> Fist)** in the laptop's `http://localhost:8080` viewer sends `{"cmd": "calibrate"}` to `192.168.137.236:5006`, triggering guided 6-class calibration on the Pi 5 with status banners rendered back in the browser. (Ensure Pi 5 firewall/ufw if active allows UDP `5006` from `192.168.137.1`.)

## 6. ROS 2 Jazzy + `hri_deployment` Integration (Servos & Digital Twin)

ROS 2 Jazzy (`ros-jazzy-ros-base`) and `ETHRoboticsClub/hri_deployment` (`hand_interfaces` + `hand_ros`) are installed on the Raspberry Pi 5 at `/opt/ros/jazzy` and `~/hri_deployment` (`ROS_DOMAIN_ID=42`).

```text
  Myo BLE / sim ──> emg_driver (/emg_raw, 200 Hz raw int8)
                         │
                         ├──> WaveFormer emg_decoder (scripts/run_pi5_ros2.py)
                         │        ├─> /grip_prediction (hand_interfaces/GripPrediction @ 20 Hz)
                         │        ├─> ~/reload_model (std_srvs/Trigger)
                         │        └─> optional UDP :5005 (80B <20f> to laptop Shadow Hand)
                         │
                         └──> hand_controller ──> /hand_joint_targets ──> servo_driver ──> /joint_states
```

Notice `emg_preprocessing` is intentionally skipped because WaveFormer operates directly on raw Myo int8 windows.

### WaveFormer -> `hand.yaml` Grip Mapping (`src/ros2/bridge.py`)

| WaveFormer Intent | `hand.yaml` Grip | Notes |
| :--- | :--- | :--- |
| `Relax` | `rest` | Rest short-circuit skips ONNX backbone |
| `Open` | `open` | Extended open hand |
| `Close` | `power` | Closed cylindrical grasp |
| `Wave-In` | `tripod` | Wrist flexion mapped to tripod grasp |
| `Wave-Out` | `point` | Wrist extension mapped to pointing |
| `Pinch` | `pinch` | Thumb + index tip pinch |

### Running ROS 2 on the Raspberry Pi 5

```bash
cd ~/bri_edge

# 1. Full simulation test (simulated Myo + simulated Feetech servos):
./run_pi5_ros2.sh sim:=true

# 2. Simulation + simultaneous UDP mirror to laptop Shadow Hand (192.168.137.1:5005):
./run_pi5_ros2.sh sim:=true enable_udp:=true udp_host:=192.168.137.1

# 3. Real Myo armband + real Feetech servos:
./run_pi5_ros2.sh

# 4. Run 6-class WaveFormer calibration over /emg_raw & trigger /emg_decoder/reload_model:
./calibrate_pi5_ros2.sh
```

## 7. Optional Systemd Auto-Start on the Pi 5

```bash
sudo cp ~/bri_edge/bri-edge.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now bri-edge.service
journalctl -u bri-edge.service -f
```
