"""Unit and parity tests for WaveFormer Raspberry Pi 5 (P0 + P1) optimizations."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.model.loader import load_waveformer_model, resolve_calibration_path
from src.model.waveformer import RotaryEmbedding, WaveFormerClassifier
from src.model.waveformer_onnx import WaveFormerONNXClassifier
from src.stream.ble_myo import BleMyoClient
from src.stream.ring_buffer import EMGRingBuffer
from src.stream.worker import StreamingInferenceWorker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
BEST_PT = MODELS_DIR / "best_model.pt"
CALIB_JSON = MODELS_DIR / "waveformer_calibration.json"
ONNX_FP32 = MODELS_DIR / "waveformer_base_fp32.onnx"
ONNX_INT8 = MODELS_DIR / "waveformer_base_int8.onnx"
COMPACT_ONNX_INT8 = MODELS_DIR / "waveformer_pi5_compact_int8.onnx"


def test_waveformer_graph_cleanup_and_folded_parity() -> None:
    """Verify optimized RotaryEmbedding, cached pos_2d, and folded WTConv2d scales match numerically."""
    rope = RotaryEmbedding(32).eval()
    x_r = torch.randn(2, 8, 81, 32)
    out_new = rope(x_r, 81)

    pos = torch.arange(81, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32))
    freqs = pos[:, None] * inv_freq[None, :]
    cos_old = torch.cos(freqs).unsqueeze(1).unsqueeze(1)
    sin_old = torch.sin(freqs).unsqueeze(1).unsqueeze(1)
    xr = x_r.permute(2, 0, 1, 3).reshape(81, 2, 8, 16, 2)
    out_old = (
        torch.stack([xr[..., 0] * cos_old - xr[..., 1] * sin_old, xr[..., 0] * sin_old + xr[..., 1] * cos_old], dim=-1)
        .reshape(81, 2, 8, 32)
        .permute(1, 2, 0, 3)
    )
    assert float((out_new - out_old).abs().max().item()) < 1e-6

    clf = WaveFormerClassifier()
    if BEST_PT.is_file():
        clf.load_pretrained_weights(BEST_PT, map_location="cpu")
    clf.eval()
    folded = clf.backbone.export_folded_copy()
    x = torch.randn(3, 1, 8, 200)
    with torch.no_grad():
        l1, e1 = clf.backbone.forward_with_embedding(x)
        l2, e2 = folded.forward_with_embedding(x)
    assert float((l1 - l2).abs().max().item()) < 1e-5
    assert float((e1 - e2).abs().max().item()) < 1e-5


def test_is_rest_short_circuit_skips_backbone(tmp_path: Path) -> None:
    """Verify calibrated Relax windows bypass the neural backbone completely."""
    rng = np.random.default_rng(11)
    t_ax = np.arange(320, dtype=np.float32) / 200.0

    def _seg(amps: list[float]) -> np.ndarray:
        s = rng.normal(0.0, 0.5, size=(8, 320)).astype(np.float32)
        for ch, amp in enumerate(amps):
            s[ch] += amp * np.sin(2.0 * np.pi * (35.0 + 3.0 * ch) * t_ax)
        return s

    segs = {
        0: _seg([1.5] * 8),
        1: _seg([35.0, 20.0, 10.0, 8.0, 8.0, 10.0, 15.0, 25.0]),
        2: _seg([12.0, 18.0, 10.0, 16.0, 22.0, 14.0, 25.0, 20.0]),
        3: _seg([14.0, 16.0, 8.0, 10.0, 15.0, 26.0, 28.0, 15.0]),
        4: _seg([38.0, 12.0, 6.0, 6.0, 8.0, 10.0, 12.0, 26.0]),
        5: _seg([24.0, 14.0, 8.0, 10.0, 16.0, 12.0, 16.0, 20.0]),
    }

    clf = WaveFormerClassifier(channels=8, window_size=200, embed_dim=64, depth=2, num_heads=4, wt_levels=2).eval()
    clf.fit_user_calibration(segs)
    clf.reset()

    rest_win = segs[0][:, -200:]
    for _ in range(3):
        intent_id, name, probs, _ang, _ctrl = clf.predict_intent_step(rest_win)
        assert intent_id == 0
        assert name == "Relax"
        assert probs[0] > 0.9

    assert clf._rest_short_circuits == 3
    assert clf._backbone_calls == 0

    active_win = segs[2][:, -200:]
    clf.predict_intent_step(active_win)
    assert clf._backbone_calls == 1

    # Incompatible embedding dim calibration file should be rejected cleanly
    calib_file = tmp_path / "wrong_dim_calib.json"
    clf.save_calibration(calib_file)
    other = WaveFormerClassifier(channels=8, window_size=200, embed_dim=128, depth=2, num_heads=4, wt_levels=2)
    assert not other.load_calibration(calib_file)


def test_worker_skips_iir_filter_for_intent_classifier() -> None:
    """Verify StreamingInferenceWorker avoids unused Butterworth/Notch work for WaveFormer."""
    clf = WaveFormerClassifier(channels=8, window_size=60, embed_dim=64, depth=2, num_heads=4, wt_levels=2).eval()
    rb = EMGRingBuffer(capacity=500, channels=8)
    worker = StreamingInferenceWorker(ring_buffer=rb, model=clf, window_size=60, step=20, device="cpu")
    chunk = np.random.randn(8, 20).astype(np.float32)
    worker.step(raw_chunk=chunk, transmit=False)

    assert np.all(worker.preprocessor.zi_notch == 0.0)
    assert np.all(worker.preprocessor.zi_bandpass == 0.0)
    assert np.all(worker.filtered_buffer == 0.0)


@pytest.mark.skipif(
    not (BEST_PT.is_file() and ONNX_FP32.is_file() and ONNX_INT8.is_file()),
    reason="Exported WaveFormer ONNX artifacts not present in models/",
)
def test_waveformer_onnx_fp32_and_int8_parity_with_worker() -> None:
    """Verify WaveFormerONNXClassifier FP32 & INT8 parity, calibration loading, and Worker stepping."""
    pt_clf = WaveFormerClassifier()
    pt_clf.load_pretrained_weights(BEST_PT, map_location="cpu")
    pt_clf.eval()

    ort_fp32 = WaveFormerONNXClassifier(ONNX_FP32, intra_op_num_threads=2)
    ort_int8 = WaveFormerONNXClassifier(ONNX_INT8, intra_op_num_threads=2)

    rng = np.random.default_rng(42)
    raw_windows = [rng.normal(0.0, 22.0, size=(8, 200)).astype(np.float32) for _ in range(4)]

    # Raw uncalibrated + multimodal feature parity
    vecs_pt, _, logits_pt = pt_clf.extract_multimodal_features_batch(raw_windows)
    vecs_fp32, _, logits_fp32 = ort_fp32.extract_multimodal_features_batch(raw_windows)
    vecs_int8, _, logits_int8 = ort_int8.extract_multimodal_features_batch(raw_windows)

    assert float(np.max(np.abs(logits_pt - logits_fp32))) < 1e-4
    assert float(np.max(np.abs(vecs_pt - vecs_fp32))) < 1e-4

    for i in range(len(raw_windows)):
        cos_v = float(np.dot(vecs_pt[i], vecs_int8[i]) / (np.linalg.norm(vecs_pt[i]) * np.linalg.norm(vecs_int8[i])))
        assert cos_v > 0.998
        _ = logits_int8[i]

    # Calibrated parity using saved user profile
    if CALIB_JSON.is_file():
        assert pt_clf.load_calibration(CALIB_JSON)
        assert ort_fp32.load_calibration(CALIB_JSON)
        assert ort_int8.load_calibration(CALIB_JSON)

    pt_clf.reset()
    ort_fp32.reset()
    ort_int8.reset()

    rb = EMGRingBuffer(capacity=1000, channels=8)
    worker = StreamingInferenceWorker(ring_buffer=rb, model=ort_int8, window_size=200, step=20, device="cpu")
    for _ in range(12):
        chunk = rng.normal(0.0, 25.0, size=(8, 20)).astype(np.float32)
        res = worker.step(raw_chunk=chunk, transmit=False)
        assert 0 <= res.intent_id < 6
        assert res.class_probs is not None and np.isclose(np.sum(res.class_probs), 1.0, atol=1e-5)

    # Active-window probability parity between PyTorch and ONNX INT8
    w_active = rng.normal(0.0, 30.0, size=(8, 200)).astype(np.float32)
    pt_clf.reset()
    ort_int8.reset()
    id_pt, _, p_pt, _, _ = pt_clf.predict_intent_step(w_active)
    id_int8, _, p_int8, _, _ = ort_int8.predict_intent_step(w_active)
    assert id_pt == id_int8
    assert float(np.max(np.abs(p_pt - p_int8))) < 0.02


@pytest.mark.skipif(not ONNX_INT8.is_file(), reason="Exported WaveFormer INT8 ONNX model not present")
def test_waveformer_onnx_has_zero_torch_dependency() -> None:
    """Verify WaveFormerONNXClassifier imports and runs in a clean subprocess without torch."""
    code = (
        "import sys; "
        "from pathlib import Path; "
        "import numpy as np; "
        "from src.model.waveformer_onnx import WaveFormerONNXClassifier; "
        "clf = WaveFormerONNXClassifier(Path('models/waveformer_base_int8.onnx'), intra_op_num_threads=2); "
        "calib = Path('models/waveformer_calibration.json'); "
        "clf.load_calibration(calib) if calib.is_file() else None; "
        "w = np.random.default_rng(0).normal(0, 20, (8, 200)).astype(np.float32); "
        "i, name, probs, ang, ctrl = clf.predict_intent_step(w); "
        "assert 'torch' not in sys.modules, 'torch was unexpectedly imported!'; "
        "assert 0 <= i < 6 and probs.shape == (6,) and ctrl.shape == (20,); "
        "print('OK_NO_TORCH', i, name)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK_NO_TORCH" in proc.stdout


@pytest.mark.skipif(
    not (COMPACT_ONNX_INT8.is_file() and BEST_PT.is_file()),
    reason="Compressed ONNX INT8 and base checkpoint not both present",
)
def test_unified_loader_and_calibration_isolation() -> None:
    """Verify load_waveformer_model dispatches .onnx vs .pt and keeps calibrations isolated."""
    compact_model, compact_path = load_waveformer_model(COMPACT_ONNX_INT8, intra_op_num_threads=2)
    assert isinstance(compact_model, WaveFormerONNXClassifier)
    assert compact_path == COMPACT_ONNX_INT8
    assert compact_model.window_size == 100
    assert compact_model.embed_dim == 128

    base_model, base_path = load_waveformer_model(BEST_PT)
    assert isinstance(base_model, WaveFormerClassifier)
    assert base_path == BEST_PT
    assert base_model.window_size == 200
    assert base_model.embed_dim == 256

    compact_calib = resolve_calibration_path(compact_path, compact_model)
    base_calib = resolve_calibration_path(base_path, base_model)
    assert compact_calib.name == "waveformer_calib_d128_w100.json"
    assert base_calib.name == "waveformer_calibration.json"
    assert compact_calib != base_calib


@pytest.mark.skipif(not COMPACT_ONNX_INT8.is_file(), reason="Compressed ONNX INT8 model not present")
def test_run_pipeline_cli_compact_onnx_mock() -> None:
    """Verify run_pipeline.py executes end-to-end with compressed ONNX INT8 at 20 Hz."""
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "run_pipeline.py"),
        "--mode",
        "mock",
        "--duration",
        "0.4",
        "--rate",
        "20.0",
        "--weights",
        str(COMPACT_ONNX_INT8),
        "--log-latency",
    ]
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=20, check=True)
    assert "INFERENCE PIPELINE EXECUTION REPORT" in proc.stdout


@pytest.mark.skipif(not COMPACT_ONNX_INT8.is_file(), reason="Compressed ONNX INT8 model not present")
def test_visualizer_initializes_with_default_compact_onnx() -> None:
    """Verify EMGVisualizerApp initializes cleanly with the default compressed ONNX INT8 model."""
    import tkinter as tk

    from src.visualization.emg_window import EMGVisualizerApp

    root = tk.Tk()
    root.withdraw()
    client = BleMyoClient(force_mock=True)
    client.start()
    try:
        app = EMGVisualizerApp(client=client, enable_udp=False, fs=200, default_time_window=1.0, root=root)
        assert isinstance(app.model, WaveFormerONNXClassifier)
        assert app.model.window_size == 100
        assert app.worker is not None and app.worker.window_size == 100
        app.on_close()
    finally:
        client.stop()
        try:
            root.destroy()
        except Exception:
            pass
