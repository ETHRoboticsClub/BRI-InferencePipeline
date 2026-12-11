"""Tests for the minimal Raspberry Pi 5 edge inference runner and deployment bundle."""

from __future__ import annotations

import io
import socket
import struct
import subprocess
import sys
import tarfile
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deploy.rpi5.deploy_to_pi import build_bundle_tar_gz, get_bundle_file_list  # noqa: E402

COMPACT_ONNX_INT8 = PROJECT_ROOT / "models" / "waveformer_pi5_compact_int8.onnx"
FORBIDDEN_HEAVY_MODULES = (
    "torch",
    "scipy",
    "mujoco",
    "mujoco_menagerie",
    "mjviser",
    "matplotlib",
    "cv2",
    "sklearn",
    "mediapipe",
    "pyriemann",
)


def test_minimal_pi5_imports_avoid_heavy_packages() -> None:
    """Verify edge modules import and wire ONNX + Worker without touching torch/scipy/GUI."""
    guard_code = textwrap.dedent(
        f"""
        import sys
        import importlib.abc

        FORBIDDEN = set({list(FORBIDDEN_HEAVY_MODULES)!r})

        class BlockHeavyFinder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                root = fullname.split(".")[0]
                if root in FORBIDDEN:
                    raise ImportError(f"Blocked forbidden heavy module in Pi 5 edge test: {{fullname}}")
                return None

        sys.meta_path.insert(0, BlockHeavyFinder())

        import numpy as np
        import yaml
        import bleak
        import onnxruntime

        import src
        from src.preprocess import preprocess_waveformer_window
        from src.model.loader import load_waveformer_model, resolve_calibration_path, resolve_default_weights_path
        from src.model.waveformer_onnx import WaveFormerONNXClassifier
        from src.stream.ring_buffer import EMGRingBuffer
        from src.stream.ble_myo import BleMyoClient
        from src.stream.worker import StreamingInferenceWorker
        from src.kinematics.udp_sender import UDPSender
        import scripts.run_pi5_edge as edge_cli

        out = preprocess_waveformer_window(np.ones((8, 100), dtype=np.float32))
        assert out.shape == (8, 100)

        rb = EMGRingBuffer(capacity=400, channels=8)
        weights = resolve_default_weights_path()
        if weights.suffix == ".onnx" and weights.is_file():
            model, _ = load_waveformer_model(weights, intra_op_num_threads=2)
            assert isinstance(model, WaveFormerONNXClassifier)
            worker = StreamingInferenceWorker(ring_buffer=rb, model=model, window_size=model.window_size, step=20)
            res = worker.step(raw_chunk=np.zeros((8, 20), dtype=np.float32), transmit=False)
            assert 0 <= res.intent_id < 6

        for name in FORBIDDEN:
            assert name not in sys.modules, f"{{name}} unexpectedly imported!"
        assert callable(edge_cli.main)
        print("ZERO_HEAVY_IMPORTS_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", guard_code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=25,
        check=True,
    )
    assert "ZERO_HEAVY_IMPORTS_OK" in proc.stdout


@pytest.mark.skipif(not COMPACT_ONNX_INT8.is_file(), reason="Compressed ONNX INT8 model not present")
def test_pi5_edge_mock_udp_delivery_without_torch_or_scipy(tmp_path: Path) -> None:
    """Verify scripts/run_pi5_edge.py streams valid 80-byte UDP packets with torch/scipy blocked."""
    # Inject a temporary sitecustomize.py blocking torch and scipy in the child subprocess.
    site_block = tmp_path / "sitecustomize.py"
    site_block.write_text(
        textwrap.dedent(
            """
            import sys
            import importlib.abc

            class BlockTorchScipy(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split(".")[0] in {"torch", "scipy", "mujoco", "matplotlib"}:
                        raise ImportError(f"Blocked {fullname}")
                    return None

            sys.meta_path.insert(0, BlockTorchScipy())
            """
        ),
        encoding="utf-8",
    )

    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    recv_sock.bind(("127.0.0.1", 0))
    recv_sock.setblocking(False)
    port = int(recv_sock.getsockname()[1])

    packets: list[tuple[float, ...]] = []
    env = dict(**__import__("os").environ)
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{tmp_path}{__import__('os').pathsep}{old_pp}" if old_pp else str(tmp_path)

    proc = subprocess.Popen(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_pi5_edge.py"),
            "--mode",
            "mock",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctrl-port",
            "15006",
            "--rate",
            "10",
            "--threads",
            "2",
            "--duration",
            "0.7",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.perf_counter() + 15.0
        while proc.poll() is None and time.perf_counter() < deadline:
            while True:
                try:
                    pkt, _ = recv_sock.recvfrom(4096)
                except BlockingIOError:
                    break
                if len(pkt) == 80:
                    packets.append(struct.unpack("<20f", pkt))
            time.sleep(0.02)
        while True:
            try:
                pkt, _ = recv_sock.recvfrom(4096)
                if len(pkt) == 80:
                    packets.append(struct.unpack("<20f", pkt))
            except BlockingIOError:
                break
        stdout, stderr = proc.communicate(timeout=10)
    finally:
        recv_sock.close()

    assert proc.returncode == 0, f"STDERR:\n{stderr}\nSTDOUT:\n{stdout}"
    assert "torch=False | scipy=False" in stdout
    assert len(packets) >= 3, f"Expected >=3 80-byte UDP packets, got {len(packets)}"
    for vals in packets:
        arr = np.asarray(vals, dtype=np.float32)
        assert arr.shape == (20,)
        assert np.all(np.isfinite(arr))
        assert np.all((arr >= 0.0) & (arr <= 1.0))


@pytest.mark.skipif(not COMPACT_ONNX_INT8.is_file(), reason="Compressed ONNX INT8 model not present")
def test_pi5_edge_benchmark_mode() -> None:
    """Verify scripts/run_pi5_edge.py --benchmark outputs active/mixed metrics cleanly."""
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_pi5_edge.py"),
            "--benchmark",
            "20",
            "--threads",
            "2",
            "--no-udp",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    assert "PI 5 EDGE BENCHMARK" in proc.stdout
    assert "Active Backbone Latency (ms):" in proc.stdout
    assert "Mixed Workload Latency  (ms):" in proc.stdout
    assert "torch=False | scipy=False" in proc.stdout


def test_pi5_bundle_manifest_is_minimal_and_lf_clean() -> None:
    """Verify the Pi 5 tarball omits .pt/mujoco/GUI files, stays < 2.5 MB, and has LF scripts."""
    entries = get_bundle_file_list(PROJECT_ROOT)
    arc_names = {arc for _, arc, _ in entries}
    assert "models/waveformer_pi5_compact_int8.onnx" in arc_names
    assert "models/waveformer_pi5_compact_meta.json" in arc_names
    assert "scripts/run_pi5_edge.py" in arc_names
    assert "requirements-pi5.txt" in arc_names
    assert "run_pi5.sh" in arc_names

    for name in arc_names:
        assert not name.endswith(".pt"), f"Bundle unexpectedly includes PyTorch weights: {name}"
        assert not name.startswith("src/sim/"), f"Bundle unexpectedly includes MuJoCo sim: {name}"
        assert not name.startswith("src/visualization/"), f"Bundle unexpectedly includes GUI viz: {name}"

    gz_bytes, raw_bytes, gz_len = build_bundle_tar_gz(PROJECT_ROOT)
    assert raw_bytes < int(2.5 * 1024 * 1024), f"Bundle uncompressed size too large: {raw_bytes} bytes"
    assert gz_len > 100_000

    with tarfile.open(fileobj=io.BytesIO(gz_bytes), mode="r:gz") as tf:
        for script_name in ("run_pi5.sh", "bri-edge.service"):
            member = tf.extractfile(script_name)
            assert member is not None
            raw = member.read()
            assert b"\r" not in raw, f"CR bytes found in bundled Linux file {script_name}"
