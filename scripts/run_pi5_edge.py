"""Ultra-minimal Raspberry Pi 5 edge inference & BLE streamer for WaveFormer INT8 ONNX.

Runs with zero PyTorch, zero SciPy, and zero GUI/MuJoCo dependencies (only numpy,
onnxruntime, bleak, pyyaml). Acquires 200 Hz raw 8-channel sEMG from the Myo armband
over BLE (or mock replay), executes WaveFormer INT8 inference, and streams 80-byte
binary UDP actuator control packets (20f) to the Shadow Hand viewer on the laptop.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import socket
import sys
import threading
import time
from typing import Any, Sequence

import numpy as np
import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kinematics.intent_mapping import CLASS_NAMES_6  # noqa: E402
from src.kinematics.udp_sender import UDPSender  # noqa: E402
from src.model.loader import (  # noqa: E402
    format_model_badge,
    load_waveformer_model,
    resolve_calibration_path,
    resolve_default_weights_path,
)
from src.stream.ble_myo import BleMyoClient  # noqa: E402
from src.stream.mock_myo import MockMyoStreamer  # noqa: E402
from src.stream.ring_buffer import EMGRingBuffer  # noqa: E402

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "src" / "params.yaml"
DEFAULT_WEIGHTS_PATH = resolve_default_weights_path(PROJECT_ROOT)


def _get_rss_mb() -> float:
    """Return current resident set size (MB) without psutil dependency."""
    status_path = pathlib.Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
        except Exception:
            pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            hproc = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
                return float(counters.WorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            pass
    try:
        import resource

        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0
    except Exception:
        return 0.0


def load_config(config_path: pathlib.Path) -> dict[str, Any]:
    """Load centralized YAML configuration or minimal fallback defaults."""
    resolved = config_path.resolve()
    if resolved.is_file():
        with open(resolved, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if isinstance(cfg, dict):
            return cfg
    return {
        "ble": {"device_address": "DC:9C:FE:88:60:AC", "discovery_timeout": 10.0, "raw_mode": True},
        "preprocessing": {"fs": 200, "channels": 8, "scale_divisor": 128.0, "hand_choice": "right", "remove_dc": True},
        "windowing": {"window_size": 100, "step": 20},
        "socket": {"host": "192.168.137.1", "port": 5005},
        "model": {"arch": "waveformer", "channels": 8, "targets": 15, "num_classes": 6},
    }


def _resolve_path(path_val: pathlib.Path) -> pathlib.Path:
    if path_val.is_file() or path_val.is_absolute():
        return path_val.resolve()
    rel = PROJECT_ROOT / path_val
    return rel.resolve() if rel.is_file() else path_val.resolve()


def _send_calib_status(
    sock: socket.socket | None,
    host: str,
    port: int,
    phase: int,
    text: str,
    detail: str,
) -> None:
    if sock is None:
        return
    payload = json.dumps(
        {
            "type": "calib_status",
            "phase": int(phase),
            "text": str(text),
            "detail": str(detail),
        }
    ).encode("utf-8")
    try:
        sock.sendto(payload, (host, port))
    except Exception:
        pass


def _collect_ring_duration(
    ring_buffer: EMGRingBuffer,
    duration_s: float,
    shutdown_event: threading.Event,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    deadline = time.perf_counter() + max(0.2, float(duration_s))
    while not shutdown_event.is_set():
        rem = deadline - time.perf_counter()
        if rem <= 0:
            break
        try:
            chunk, _ = ring_buffer.pop_at_least(1, timeout=min(0.1, rem))
            chunks.append(chunk)
        except TimeoutError:
            continue
    if not chunks:
        return np.zeros((ring_buffer.channels, 1), dtype=np.float32)
    return np.concatenate(chunks, axis=1)


def run_interactive_6class_calibration(
    model: Any,
    ring_buffer: EMGRingBuffer,
    calib_path: pathlib.Path,
    shutdown_event: threading.Event,
    status_sock: socket.socket | None = None,
    host: str = "192.168.137.1",
    port: int = 5005,
    prep_s: float = 1.0,
    hold_s: float = 2.5,
) -> bool:
    """Guided 6-class calibration on the Pi 5, streaming status banners to the laptop viewer."""
    class_names = tuple(getattr(model, "class_names", CLASS_NAMES_6))
    prompts = (
        "Keep arm completely relaxed (baseline)",
        "Extend all 5 fingers wide open",
        "Make a firm closed fist",
        "Flex wrist inward (Wave-In)",
        "Extend wrist outward (Wave-Out)",
        "Pinch thumb and index finger together",
    )
    segments: dict[int, np.ndarray] = {}
    print("\n=== Guided 6-Class WaveFormer Calibration Starting ===", flush=True)

    for idx, name in enumerate(class_names):
        if shutdown_event.is_set():
            return False
        hint = prompts[idx] if idx < len(prompts) else f"Perform {name}"
        print(f"[CALIB {idx + 1}/{len(class_names)}] Prepare: {name} ({prep_s:.1f}s) - {hint}", flush=True)
        _send_calib_status(
            status_sock,
            host,
            port,
            phase=1,
            text=f"CALIB ({idx + 1}/{len(class_names)}) PREP: {name.upper()}",
            detail=hint,
        )
        # Drain stale samples during prep window so only fresh gesture EMG enters the hold segment.
        _ = _collect_ring_duration(ring_buffer, prep_s, shutdown_event)
        if shutdown_event.is_set():
            return False

        print(f"[CALIB {idx + 1}/{len(class_names)}] HOLD NOW: {name} ({hold_s:.1f}s)", flush=True)
        _send_calib_status(
            status_sock,
            host,
            port,
            phase=2,
            text=f"CALIB ({idx + 1}/{len(class_names)}) HOLD: {name.upper()} ({hold_s:.1f}s)",
            detail=hint,
        )
        seg = _collect_ring_duration(ring_buffer, hold_s, shutdown_event)
        if seg.shape[1] < max(40, int(getattr(model, "window_size", 100))):
            print(f"[CALIB] Insufficient samples ({seg.shape[1]}) for {name}; aborting calibration.", flush=True)
            _send_calib_status(
                status_sock,
                host,
                port,
                phase=0,
                text="Calibration aborted (no EMG stream)",
                detail="Ensure Myo armband is connected and streaming",
            )
            return False
        segments[idx] = seg

    info = model.fit_user_calibration(segments)
    model.save_calibration(calib_path)
    model.reset()
    perm = info.get("channel_perm", list(range(8)))
    print(f"[CALIB DONE] Saved {calib_path} | channel_perm={perm}", flush=True)
    _send_calib_status(
        status_sock,
        host,
        port,
        phase=3,
        text="6-CLASS CALIBRATION COMPLETE",
        detail=f"Saved {calib_path.name} (perm={perm})",
    )
    return True


def _format_latency_summary(samples_ms: Sequence[float]) -> dict[str, float]:
    if not samples_ms:
        return {"count": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "count": float(arr.size),
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def run_benchmark(
    model: Any,
    n_steps: int,
    step_samples: int,
    udp_sender: UDPSender | None,
) -> int:
    """Measure active ONNX backbone latency, overall step latency, Rest short-circuit %, and RSS."""
    channels = int(getattr(model, "channels", 8))
    win_size = int(getattr(model, "window_size", 100))
    rng = np.random.default_rng(7)

    # Warm up ORT execution plan before timing.
    warmup_win = rng.normal(0.0, 25.0, size=(channels, win_size)).astype(np.float32)
    for _ in range(5):
        model.predict_intent_step(warmup_win, step_increment=step_samples, window_end_index=win_size - 1)
    model.reset()

    rest_win = rng.normal(0.0, 1.5, size=(channels, win_size)).astype(np.float32)
    active_win = rng.normal(0.0, 28.0, size=(channels, win_size)).astype(np.float32)

    active_ms: list[float] = []
    mixed_ms: list[float] = []

    for i in range(n_steps):
        t0 = time.perf_counter()
        _, _, _, _, ctrl = model.predict_intent_step(
            active_win,
            step_increment=step_samples,
            window_end_index=(i + 1) * step_samples - 1,
        )
        if udp_sender is not None:
            udp_sender.send(ctrl)
        active_ms.append((time.perf_counter() - t0) * 1000.0)

    model.reset()
    calls_before = int(getattr(model, "_backbone_calls", 0))
    sc_before = int(getattr(model, "_rest_short_circuits", 0))

    # Realistic ~65% Rest / 35% Active workload matching continuous online use.
    for i in range(n_steps):
        win = active_win if (i % 3 == 0) else rest_win
        t0 = time.perf_counter()
        _, _, _, _, ctrl = model.predict_intent_step(
            win,
            step_increment=step_samples,
            window_end_index=(i + 1) * step_samples - 1,
        )
        if udp_sender is not None:
            udp_sender.send(ctrl)
        mixed_ms.append((time.perf_counter() - t0) * 1000.0)

    calls_delta = int(getattr(model, "_backbone_calls", 0)) - calls_before
    sc_delta = int(getattr(model, "_rest_short_circuits", 0)) - sc_before
    sc_pct = (100.0 * sc_delta / max(1, calls_delta + sc_delta))

    act = _format_latency_summary(active_ms)
    mix = _format_latency_summary(mixed_ms)
    rss_mb = _get_rss_mb()

    print("=" * 72, flush=True)
    print(f"PI 5 EDGE BENCHMARK ({format_model_badge(getattr(model, 'onnx_path', 'model'), model)})", flush=True)
    print(
        f"Steps: {n_steps} active + {n_steps} mixed | Window: {win_size}x{channels} | "
        f"torch={'torch' in sys.modules} | scipy={'scipy' in sys.modules}",
        flush=True,
    )
    print(
        f"Active Backbone Latency (ms): mean={act['mean']:.2f}  p50={act['p50']:.2f}  "
        f"p95={act['p95']:.2f}  p99={act['p99']:.2f}  max={act['max']:.2f}",
        flush=True,
    )
    print(
        f"Mixed Workload Latency  (ms): mean={mix['mean']:.2f}  p50={mix['p50']:.2f}  "
        f"p95={mix['p95']:.2f}  p99={mix['p99']:.2f}  Rest Short-Circuit={sc_pct:.1f}%",
        flush=True,
    )
    print(f"Process RSS Memory: {rss_mb:.1f} MB", flush=True)
    print("=" * 72, flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Minimal Raspberry Pi 5 WaveFormer ONNX INT8 BLE->UDP Edge Inference Runner.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", type=str, default="192.168.137.1", help="Laptop Shadow Hand IP over Wi-Fi hotspot.")
    parser.add_argument("--port", type=int, default=5005, help="Target UDP port for 20f Shadow Hand controls.")
    parser.add_argument("--ctrl-port", type=int, default=5006, help="Local UDP port for remote calibration commands.")
    parser.add_argument(
        "--mode",
        choices=["ble", "mock"],
        default="ble",
        help="Acquisition mode: physical BLE or mock.",
    )
    parser.add_argument(
        "--mac",
        type=str,
        default=None,
        help="Myo BLE MAC address (defaults to src/params.yaml; pass 'auto' to scan by name/UUID).",
    )
    parser.add_argument("--data", type=pathlib.Path, default=None, help="Optional .npz recording path for --mode mock.")
    parser.add_argument("--weights", type=pathlib.Path, default=DEFAULT_WEIGHTS_PATH, help="WaveFormer .onnx path.")
    parser.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG_PATH, help="YAML configuration path.")
    parser.add_argument("--calibration", type=pathlib.Path, default=None, help="Explicit WaveFormer calibration JSON.")
    parser.add_argument("--threads", type=int, default=4, help="ONNX Runtime intra-op CPU threads.")
    parser.add_argument("--rate", type=float, default=10.0, help="Target inference rate in Hz (10.0 or 20.0).")
    parser.add_argument("--duration", type=float, default=0.0, help="Run duration in seconds (0 = continuous).")
    parser.add_argument("--calibrate", action="store_true", default=False, help="Run 6-class calibration on startup.")
    parser.add_argument("--benchmark", type=int, default=0, help="Run N benchmark iterations and exit.")
    parser.add_argument(
        "--benchmark-udp",
        action="store_true",
        default=False,
        help="Transmit UDP packets during benchmark.",
    )
    parser.add_argument("--log-latency", action="store_true", default=False, help="Print every inference step.")
    parser.add_argument("--stats-interval", type=float, default=5.0, help="Periodic summary line interval in seconds.")
    parser.add_argument("--no-udp", action="store_true", default=False, help="Disable UDP transmission (dry run).")
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.port <= 0 or args.port > 65535:
        parser.error(f"--port must be in [1, 65535], got {args.port}")
    if args.ctrl_port <= 0 or args.ctrl_port > 65535:
        parser.error(f"--ctrl-port must be in [1, 65535], got {args.ctrl_port}")
    if args.rate <= 0:
        parser.error(f"--rate must be > 0, got {args.rate}")
    if args.duration < 0:
        parser.error(f"--duration must be >= 0, got {args.duration}")
    if args.threads < 1:
        parser.error(f"--threads must be >= 1, got {args.threads}")
    return args


def run_edge(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    prep_cfg = cfg.get("preprocessing", {})
    ble_cfg = cfg.get("ble", {})
    fs = int(prep_cfg.get("fs", 200))
    channels = int(prep_cfg.get("channels", 8))
    step_samples = max(1, int(round(fs / float(args.rate))))

    weights_path = _resolve_path(args.weights)
    if weights_path.suffix.lower() != ".onnx":
        raise ValueError(f"Pi 5 edge runner supports .onnx models only (got {weights_path}).")

    model, resolved_weights = load_waveformer_model(
        weights_path,
        cfg=cfg,
        intra_op_num_threads=int(args.threads),
        project_root=PROJECT_ROOT,
    )
    win_size = int(getattr(model, "window_size", 100))

    calib_path = _resolve_path(args.calibration) if args.calibration is not None else resolve_calibration_path(
        resolved_weights, model
    )
    if not calib_path.is_file():
        alt = PROJECT_ROOT / "models" / calib_path.name
        if alt.is_file():
            calib_path = alt

    calib_loaded = bool(calib_path.is_file() and model.load_calibration(calib_path))
    badge = format_model_badge(resolved_weights, model)

    udp_sender: UDPSender | None = None
    if not args.no_udp and (args.benchmark == 0 or args.benchmark_udp):
        udp_sender = UDPSender(host=args.host, port=args.port)

    if args.benchmark > 0:
        try:
            return run_benchmark(model, n_steps=int(args.benchmark), step_samples=step_samples, udp_sender=udp_sender)
        finally:
            if udp_sender is not None:
                udp_sender.close()

    print(
        f"[PI5-EDGE] {badge} | threads={args.threads} | window={win_size}x{channels} | "
        f"step={step_samples} ({fs / step_samples:.1f} Hz) | udp={args.host}:{args.port} "
        f"({'disabled' if udp_sender is None else 'enabled'}) | "
        f"calib={'loaded:' + calib_path.name if calib_loaded else 'none'}",
        flush=True,
    )

    ring_buffer = EMGRingBuffer(capacity=max(2000, win_size * 4), channels=channels)
    raw_buf = np.zeros((channels, win_size), dtype=np.float32)

    ctrl_sock: socket.socket | None = None
    try:
        ctrl_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        ctrl_sock.bind(("0.0.0.0", int(args.ctrl_port)))
        ctrl_sock.setblocking(False)
    except OSError as exc:
        print(f"[PI5-EDGE] Control UDP bind on :{args.ctrl_port} skipped ({exc})", flush=True)
        if ctrl_sock is not None:
            ctrl_sock.close()
            ctrl_sock = None

    streamer: MockMyoStreamer | None = None
    ble_client: BleMyoClient | None = None

    if args.mode == "mock":
        streamer = MockMyoStreamer(
            destination=ring_buffer,
            data_source=args.data,
            sample_rate=float(fs),
            channels=channels,
        )
    else:
        raw_mac = args.mac if args.mac is not None else ble_cfg.get("device_address")
        target_mac = None if (raw_mac is None or str(raw_mac).strip().lower() in ("", "auto", "scan")) else str(raw_mac)
        ble_client = BleMyoClient(
            destination=ring_buffer,
            device_address=target_mac,
            discovery_timeout=float(ble_cfg.get("discovery_timeout", 10.0)),
            raw_mode=bool(ble_cfg.get("raw_mode", True)),
            mock_fallback=False,
            force_mock=False,
            share_connection=False,
        )

    shutdown_event = threading.Event()

    def _on_signal(sig: int, _frame: Any) -> None:
        _ = sig
        shutdown_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)

    # Warm up ONNX session before live stream enters the hot loop.
    _ = model.predict_intent_step(np.zeros((channels, win_size), dtype=np.float32))
    model.reset()

    compute_ms_hist: list[float] = []
    transport_ms_hist: list[float] = []
    steps_completed = 0
    samples_processed = 0
    t_start = time.perf_counter()

    try:
        if streamer is not None:
            streamer.start()
        elif ble_client is not None:
            print("[PI5-EDGE] Waiting for BLE Myo armband stream...", flush=True)
            ble_client.start(wait_ready=False)

        t_start = time.perf_counter()
        if args.calibrate:
            # Wait briefly for initial samples before beginning guided calibration.
            deadline = time.perf_counter() + 20.0
            while not shutdown_event.is_set() and time.perf_counter() < deadline:
                if ring_buffer.total_pushed >= 10:
                    break
                shutdown_event.wait(0.05)
            run_interactive_6class_calibration(
                model=model,
                ring_buffer=ring_buffer,
                calib_path=calib_path,
                shutdown_event=shutdown_event,
                status_sock=udp_sender.sock if udp_sender is not None else None,
                host=args.host,
                port=args.port,
            )
            raw_buf.fill(0.0)

        last_stats_t = time.perf_counter()
        latest_name = "Relax"
        latest_conf = 0.0

        while not shutdown_event.is_set():
            elapsed = time.perf_counter() - t_start
            if args.duration > 0 and elapsed >= args.duration:
                break

            if ctrl_sock is not None:
                remote_calib_requested = False
                while True:
                    try:
                        pkt, _ = ctrl_sock.recvfrom(1024)
                    except BlockingIOError:
                        break
                    except OSError:
                        break
                    if pkt.startswith(b"{"):
                        try:
                            if json.loads(pkt.decode("utf-8")).get("cmd") == "calibrate":
                                remote_calib_requested = True
                        except Exception:
                            pass
                if remote_calib_requested:
                    run_interactive_6class_calibration(
                        model=model,
                        ring_buffer=ring_buffer,
                        calib_path=calib_path,
                        shutdown_event=shutdown_event,
                        status_sock=udp_sender.sock if udp_sender is not None else None,
                        host=args.host,
                        port=args.port,
                    )
                    raw_buf.fill(0.0)
                    continue

            try:
                chunk, timestamps = ring_buffer.pop_at_least(step_samples, timeout=0.25)
            except TimeoutError:
                continue

            t_comp0 = time.perf_counter()
            n_new = int(chunk.shape[1])
            if n_new >= win_size:
                raw_buf[:, :] = chunk[:, -win_size:]
            else:
                raw_buf[:, :-n_new] = raw_buf[:, n_new:]
                raw_buf[:, -n_new:] = chunk
            samples_processed += n_new

            _, intent_name, probs, _, controls = model.predict_intent_step(
                raw_buf,
                step_increment=n_new,
                window_end_index=samples_processed - 1,
            )
            comp_ms = (time.perf_counter() - t_comp0) * 1000.0

            if udp_sender is not None:
                udp_sender.send(controls)

            t_done = time.perf_counter()
            trans_ms = max(0.0, (t_done - float(timestamps[-1])) * 1000.0) if timestamps.size > 0 else comp_ms

            steps_completed += 1
            compute_ms_hist.append(comp_ms)
            transport_ms_hist.append(trans_ms)
            latest_name = str(intent_name)
            latest_conf = float(np.max(probs)) * 100.0 if probs is not None else 0.0

            if args.log_latency:
                print(
                    f"[STEP {steps_completed:5d}] {latest_name:<8s} ({latest_conf:5.1f}%) | "
                    f"comp={comp_ms:5.2f} ms | trans={trans_ms:5.2f} ms",
                    flush=True,
                )
            elif args.stats_interval > 0 and (t_done - last_stats_t) >= args.stats_interval:
                comp_s = _format_latency_summary(compute_ms_hist[-100:])
                calls = int(getattr(model, "_backbone_calls", 0))
                scs = int(getattr(model, "_rest_short_circuits", 0))
                sc_pct = 100.0 * scs / max(1, calls + scs)
                print(
                    f"[LIVE] steps={steps_completed} | intent={latest_name:<8s} ({latest_conf:5.1f}%) | "
                    f"comp_mean={comp_s['mean']:.2f}ms p95={comp_s['p95']:.2f}ms | "
                    f"rest_skip={sc_pct:.1f}% | dropped={ring_buffer.dropped_count} | rss={_get_rss_mb():.1f}MB",
                    flush=True,
                )
                last_stats_t = t_done

    finally:
        total_elapsed = max(1e-6, time.perf_counter() - t_start)
        if streamer is not None:
            streamer.stop(timeout=1.0)
        if ble_client is not None:
            ble_client.stop(timeout=1.0)
        if udp_sender is not None:
            udp_sender.close()
        if ctrl_sock is not None:
            ctrl_sock.close()

        comp_s = _format_latency_summary(compute_ms_hist)
        trans_s = _format_latency_summary(transport_ms_hist)
        calls = int(getattr(model, "_backbone_calls", 0))
        scs = int(getattr(model, "_rest_short_circuits", 0))
        sc_pct = 100.0 * scs / max(1, calls + scs)
        print(
            "\n"
            + "=" * 72
            + f"\nPI 5 EDGE SUMMARY | steps={steps_completed} ({steps_completed / total_elapsed:.1f} Hz) | "
            + f"samples={samples_processed} | dropped={ring_buffer.dropped_count}\n"
            + f"Compute   (ms): mean={comp_s['mean']:.2f}  p50={comp_s['p50']:.2f}  "
            + f"p95={comp_s['p95']:.2f}  p99={comp_s['p99']:.2f}  max={comp_s['max']:.2f}\n"
            + f"Transport (ms): mean={trans_s['mean']:.2f}  p50={trans_s['p50']:.2f}  "
            + f"p95={trans_s['p95']:.2f}  p99={trans_s['p99']:.2f}  max={trans_s['max']:.2f}\n"
            + f"Rest Short-Circuit: {sc_pct:.1f}% ({scs}/{calls + scs}) | "
            + f"RSS: {_get_rss_mb():.1f} MB | torch={'torch' in sys.modules} | scipy={'scipy' in sys.modules}\n"
            + "=" * 72,
            flush=True,
        )

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run_edge(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
