# BRI Inference Pipeline (ReactEMG 6-Class Classifier Branch)

Real-time discrete sEMG gesture intent detection and MuJoCo Shadow Hand control powered by the **ReactEMG (`Any2Any_Model`)** 6-class masked multimodal transformer (*Wang, Zhu et al., arXiv:2506.19815*) with smoothed look-ahead aggregation (`lookahead=50`, `step=20`, `10 Hz` UDP control cadence) on the `reactemg-distinct-classifier` branch.

Supported gesture taxonomy (`num_classes=6`): `Relax`, `Open`, `Close`, `Wave-In`, `Wave-Out`, and `Pinch`.

## Single-Click Launch (Windows)

Double-click either launcher in the parent workspace folder `C:\Users\pette\Documents\ETHRC_HRI`:
- **`run_reactemg_inference.bat`** — One-click launch of the MuJoCo Shadow Hand viewer (`http://localhost:8080`), browser window, and live Myo armband BLE ReactEMG visualizer + UDP controller.
- **`run_reactemg_mock.bat`** — One-click launch in hardware-free mock replay mode with the MuJoCo Shadow Hand viewer and live visualizer.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # or source .venv/Scripts/activate on Windows Git Bash
pip install -e ".[dev]"
```

## Structure

```
run.sh                       launch MuJoCo Shadow Hand viewer + ReactEMG real-time inference (+ HUD when no args)
view_emg.sh                  launch MuJoCo Shadow Hand viewer + live 8-channel EMG & intent GUI
scan_myo.sh                  scan for nearby Myo armbands over BLE
record_and_train.sh          launch recording utility script
shadow_hand_specs.json       physical joint and actuator limits for the Shadow Hand
scripts/
  run_pipeline.py            CLI entry point for real-time streaming inference
  view_emg.py                real-time oscilloscope, 6-class intent & finger monitor GUI
  scan_myo.py                BLE scanner utility
src/
  params.yaml                ReactEMG preprocessing, look-ahead windowing, 6-class poses, and UDP parameters
  preprocess.py              Preprocess: ReactEMG medfilt(k=3) -> |x| / 128.0 + legacy causal SOS filters
  model/
    base.py                  BaseEMGModel: model-agnostic interface contract
    reactemg.py              Any2Any_Model, LookaheadLogitAggregator, and ReactEMGClassifier
    model.py                 Model export (ReactEMGClassifier)
  kinematics/
    intent_mapping.py        6-class IntentPoseMapper (15-DOF hand + wrist overrides + EMA smoothing)
    mapping.py               closed-form mapping from 15 finger joint angles to 20 Shadow Hand actuators
    udp_sender.py            UDP client transmitting 20 float32 controls (`20f`) on port 5005
  sim/
    config.py                Shadow Hand model configuration
    sim.py                   MuJoCo + mjviser web visualizer (`python -m src.sim`)
  stream/
    ring_buffer.py           thread-safe circular buffer for multi-channel EMG
    ble_myo.py               raw 200 Hz BLE client for the Thalmic Myo armband
    mock_myo.py              200 Hz replay / synthetic streamer for offline testing
    worker.py                StreamingInferenceWorker: 10 Hz inference & look-ahead control loop
  visualization/
    emg_window.py            Tkinter + Matplotlib live diagnostic GUI
tests/                       unit and integration test suite
```

## Bash Usage

### 1. Run End-to-End Inference + Shadow Hand Simulator
```bash
./run.sh --mode auto
```
Starts the MuJoCo Shadow Hand web viewer (`http://localhost:8080` via `python -m src.sim`), opens your browser, and streams real-time 6-class ReactEMG controls over UDP (`127.0.0.1:5005`). Running `./run.sh` with no arguments also opens the live EMG/intent HUD window. For offline replay without hardware:
```bash
./run.sh --mode mock --duration 10 --log-latency
```

### 2. Live EMG & Intent Monitor + MuJoCo Simulator
```bash
./view_emg.sh
```

### 3. Run Tests
```bash
pytest
```
