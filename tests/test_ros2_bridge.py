"""Tests for the WaveFormer ROS 2 bridge adapter, grip mapping, UDP mirroring, and Pi 5 bundle."""

from __future__ import annotations

import io
import socket
import struct
import subprocess
import sys
import tarfile
import textwrap
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deploy.rpi5.deploy_to_pi import build_bundle_tar_gz, get_bundle_file_list  # noqa: E402
from src.ros2.bridge import WaveFormerRosAdapter  # noqa: E402

COMPACT_ONNX_INT8 = PROJECT_ROOT / "models" / "waveformer_pi5_compact_int8.onnx"
VALID_HAND_YAML_GRIPS = {"rest", "open", "power", "pinch", "tripod", "point", "key"}


def test_ros2_bridge_imports_and_runs_without_rclpy_torch_or_scipy() -> None:
    """Verify src.ros2.bridge avoids rclpy, torch, scipy, mujoco, and matplotlib."""
    code = textwrap.dedent(
        """
        import sys
        import importlib.abc
        import numpy as np

        FORBIDDEN = {"torch", "scipy", "mujoco", "matplotlib", "rclpy"}

        class BlockForbidden(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in FORBIDDEN:
                    raise ImportError(f"Blocked forbidden module: {fullname}")
                return None

        sys.meta_path.insert(0, BlockForbidden())

        from src.ros2.bridge import DEFAULT_WAVEFORMER_TO_HAND_GRIP_MAP, WaveFormerRosAdapter

        adapter = WaveFormerRosAdapter(threads=2, rate_hz=20.0)
        try:
            assert set(DEFAULT_WAVEFORMER_TO_HAND_GRIP_MAP.values()).issubset(
                {"rest", "open", "power", "pinch", "tripod", "point", "key"}
            )
            emitted = []
            for _ in range(110):
                res = adapter.push_sample(np.zeros(8, dtype=np.float32))
                if res is not None:
                    emitted.append(res)
            assert len(emitted) >= 1
            for name in FORBIDDEN:
                assert name not in sys.modules, f"{name} unexpectedly imported!"
        finally:
            adapter.close()
        print("ROS2_BRIDGE_ISOLATION_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=25,
        check=True,
    )
    assert "ROS2_BRIDGE_ISOLATION_OK" in proc.stdout


@pytest.mark.skipif(not COMPACT_ONNX_INT8.is_file(), reason="Compressed ONNX INT8 model not present")
def test_ros2_adapter_cadence_grip_mapping_reload_and_udp() -> None:
    """Verify 200->20 Hz sample ingestion, valid hand.yaml grips, calibration reload, and UDP send."""
    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    recv_sock.bind(("127.0.0.1", 0))
    recv_sock.settimeout(0.5)
    port = int(recv_sock.getsockname()[1])

    adapter = WaveFormerRosAdapter(
        threads=2,
        fs=200,
        rate_hz=20.0,
        udp_host="127.0.0.1",
        udp_port=port,
    )
    try:
        assert adapter.step_samples == 10
        assert set(adapter.mapped_class_names).issubset(VALID_HAND_YAML_GRIPS)

        rng = np.random.default_rng(9)
        results = []
        # 140 samples @ 200 Hz with window_size=100, step=10 -> emissions at samples 100, 110, 120, 130, 140 (5 total).
        for _ in range(140):
            sample = rng.normal(0.0, 24.0, size=8).astype(np.float32)
            res = adapter.push_sample(sample)
            if res is not None:
                results.append(res)

        assert len(results) == 5
        for res in results:
            assert res.grip in VALID_HAND_YAML_GRIPS
            assert set(res.class_names).issubset(VALID_HAND_YAML_GRIPS)
            assert 0 <= res.grip_id < len(res.probabilities)
            assert np.isclose(sum(res.probabilities), 1.0, atol=1e-4)
            assert np.isclose(res.confidence, res.probabilities[res.grip_id], atol=1e-6)
            assert res.activity >= 0.0
            assert res.controls_20.shape == (20,)

        packets: list[bytes] = []
        while len(packets) < 5:
            try:
                pkt, _ = recv_sock.recvfrom(4096)
                if len(pkt) == 80:
                    packets.append(pkt)
            except socket.timeout:
                break
        assert len(packets) == 5
        vals = np.asarray(struct.unpack("<20f", packets[-1]), dtype=np.float32)
        assert np.all(np.isfinite(vals)) and np.all((vals >= 0.0) & (vals <= 1.0))

        # Test reload_calibration cleanly handles missing file and custom grip mapping.
        ok, msg = adapter.reload_calibration(PROJECT_ROOT / "models" / "does_not_exist_calib.json")
        assert ok is False
        assert "not loaded" in msg.lower()

        custom_adapter = WaveFormerRosAdapter(
            threads=1,
            grip_map={"Wave-In": "key"},
        )
        try:
            assert "key" in custom_adapter.mapped_class_names
        finally:
            custom_adapter.close()
    finally:
        adapter.close()
        recv_sock.close()


def test_pi5_bundle_includes_ros2_interfaces_with_lf_endings() -> None:
    """Verify deploy bundle packages all ROS 2 scripts/launch files with LF endings under 2.5 MB."""
    arc_names = {arc for _, arc, _ in get_bundle_file_list(PROJECT_ROOT)}
    for required in (
        "src/ros2/__init__.py",
        "src/ros2/bridge.py",
        "scripts/run_pi5_ros2.py",
        "scripts/run_pi5_ros2_calibration.py",
        "waveformer_pi.launch.py",
        "run_pi5_ros2.sh",
        "calibrate_pi5_ros2.sh",
    ):
        assert required in arc_names, f"Missing ROS 2 bundle entry: {required}"

    gz_bytes, raw_bytes, _ = build_bundle_tar_gz(PROJECT_ROOT)
    assert raw_bytes < int(2.5 * 1024 * 1024)
    with tarfile.open(fileobj=io.BytesIO(gz_bytes), mode="r:gz") as tf:
        for lf_name in ("run_pi5.sh", "run_pi5_ros2.sh", "calibrate_pi5_ros2.sh", "waveformer_pi.launch.py"):
            member = tf.extractfile(lf_name)
            assert member is not None
            assert b"\r" not in member.read(), f"CRLF detected in {lf_name}"
