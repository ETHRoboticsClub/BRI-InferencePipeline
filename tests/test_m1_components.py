"""Unit and regression tests for core preprocessing, WaveFormer classifier, and ReactEMG compat."""

import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.model import BaseEMGModel, Model, ReactEMGClassifier
from src.preprocess import Preprocess, preprocess_waveformer_window

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_params_yaml_structure() -> None:
    """Verify src/params.yaml contains all required WaveFormer & runtime fields."""
    params_path = REPO_ROOT / "src" / "params.yaml"
    assert params_path.is_file(), f"Missing params.yaml at {params_path}"

    with open(params_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    assert "preprocessing" in params
    prep = params["preprocessing"]
    assert prep["mode"] == "waveformer"
    assert prep["fs"] == 200
    assert prep["bandpass"] == [15, 95]
    assert prep["notch"] == 50
    assert prep["channels"] == 8

    assert "windowing" in params
    win = params["windowing"]
    assert win["sub_window"] == 200
    assert win["step"] == 20
    assert win["queue_len"] == 1
    assert win["lookahead"] == 0
    assert win["total_window"] == (win["queue_len"] - 1) * win["step"] + win["sub_window"]

    assert "model" in params
    assert params["model"]["arch"] == "waveformer"
    assert params["model"]["num_classes"] == 6
    assert params["model"]["window_size"] == 200
    assert "intent_control" in params

    assert "socket" in params
    sock = params["socket"]
    assert sock["host"] == "127.0.0.1"
    assert sock["port"] == 5005

    assert "kinematics" in params
    kin = params["kinematics"]
    assert kin["rest_angle_deg"] == 180.0
    assert "neutral_wrist" in kin
    assert "flex_ranges" in kin
    assert "tendon_weights" in kin


def test_preprocess_filter_design() -> None:
    """Verify SOS filter shapes and properties."""
    prep = Preprocess(fs=200, bandpass=[15, 95], notch=50, channels=8)
    assert prep.notch.shape == (1, 6)
    assert prep.bandpass.shape == (4, 6)
    assert prep.zi_notch.shape == (1, 8, 2)
    assert prep.zi_bandpass.shape == (4, 8, 2)


def test_preprocess_batch_filtering() -> None:
    """Verify batch filtering on 2D and 3D arrays."""
    prep = Preprocess(fs=200, bandpass=[15, 95], notch=50, channels=8)

    x_2d = np.random.randn(8, 400).astype(np.float32)
    y_2d = prep(x_2d)
    assert y_2d.shape == (8, 400)
    assert y_2d.dtype == np.float32

    x_3d = np.random.randn(3, 8, 400).astype(np.float32)
    y_3d = prep(x_3d)
    assert y_3d.shape == (3, 8, 400)
    assert y_3d.dtype == np.float32


def test_preprocess_stateful_streaming_equivalence() -> None:
    """Verify that causal streaming chunk filtering matches whole-array filtering."""
    prep_batch = Preprocess(fs=200, bandpass=[15, 95], notch=50, channels=8)
    prep_stream = Preprocess(fs=200, bandpass=[15, 95], notch=50, channels=8)

    np.random.seed(42)
    total_samples = 400
    chunk_size = 20
    x = np.random.randn(8, total_samples).astype(np.float64)

    y_batch = prep_batch(x)

    prep_stream.reset_state(channels=8)
    chunks = []
    for i in range(0, total_samples, chunk_size):
        chunk = x[:, i : i + chunk_size]
        filtered_chunk = prep_stream.filter_chunk(chunk)
        chunks.append(filtered_chunk)
    y_stream = np.concatenate(chunks, axis=-1)

    max_diff = np.max(np.abs(y_batch - y_stream))
    assert max_diff < 1e-6, f"Streaming and batch filtering diverged! Max diff: {max_diff}"


def test_preprocess_single_sample_and_reset() -> None:
    """Verify single-sample filtering and state reset."""
    prep = Preprocess(channels=8)
    sample = np.random.randn(8).astype(np.float32)
    filtered = prep.filter_chunk(sample)
    assert filtered.shape == (8,)

    prep.reset_state()
    assert np.all(prep.zi_notch == 0.0)
    assert np.all(prep.zi_bandpass == 0.0)


def test_base_emg_model_custom_subclass() -> None:
    """Verify developers can subclass BaseEMGModel to plug in any custom architecture."""

    class CustomConvModel(BaseEMGModel):
        def __init__(self) -> None:
            super().__init__(channels=8, targets=15, window_size=240)
            self.conv = torch.nn.Conv1d(8, 15, kernel_size=5, padding=2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = self.conv(x).mean(dim=-1)
            return torch.sigmoid(feat) * 180.0

    custom = CustomConvModel()
    win = np.random.randn(8, 240).astype(np.float32)
    angles = custom.predict_window(win)
    assert angles.shape == (15,)
    assert np.all((angles >= 0.0) & (angles <= 180.0))


def test_waveformer_model_forward_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Verify WaveFormer Model forward pass, predict_window, and checkpoint roundtrip."""
    raw_win = np.random.default_rng(0).integers(-64, 65, size=(8, 200)).astype(np.float32)
    cond_cw = preprocess_waveformer_window(raw_win, hand_choice="right", remove_dc=True)
    assert cond_cw.shape == (8, 200)
    assert np.all(np.abs(cond_cw.mean(axis=-1)) < 1e-5)

    model = Model(channels=8, targets=15, num_classes=6, window_size=200)
    model.eval()

    x_batch = torch.randn(2, 8, 200)
    y_batch = model(x_batch)
    assert y_batch.shape == (2, 15)
    assert torch.all((y_batch >= 0.0) & (y_batch <= 180.0))

    angles = model.predict_window(raw_win)
    assert angles.shape == (15,)
    assert (angles >= 0.0).all() and (angles <= 180.0).all()
    assert model.last_class_probs.shape == (6,)
    assert np.isclose(np.sum(model.last_class_probs), 1.0, atol=1e-5)

    ckpt_path = tmp_path / "test_waveformer.pt"
    torch.save(
        {
            "arch": "waveformer",
            "model_state_dict": model.backbone.state_dict(),
            "args_dict": {
                "arch": "waveformer",
                "channels": 8,
                "num_classes": 6,
                "window_size": 200,
                "patch_size": [1, 20],
                "embed_dim": 256,
                "depth": 6,
                "num_heads": 8,
                "mlp_ratio": 2.0,
                "wt_levels": 3,
                "wt_type": "db1",
                "wt_kernel_size": 3,
            },
        },
        ckpt_path,
    )

    model2 = Model(channels=8, targets=15, num_classes=6, window_size=200)
    model2.load_pretrained_weights(ckpt_path, map_location="cpu")
    model2.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(x_batch), model2(x_batch), atol=1e-5, rtol=1e-5)


def test_legacy_reactemg_classifier_still_works() -> None:
    """Verify legacy ReactEMGClassifier remains importable and runnable."""
    legacy = ReactEMGClassifier(channels=8, targets=15, num_classes=6, window_size=120)
    legacy.eval()
    angles = legacy.predict_window(np.zeros((8, 120), dtype=np.float32))
    assert angles.shape == (15,)


def test_model_forward_latency_device() -> None:
    """Verify WaveFormer inference latency on target runtime device is well under 10 Hz budget."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Model(channels=8, targets=15, num_classes=6, window_size=200).to(dev)
    model.eval()
    win = np.random.randn(8, 200).astype(np.float32)

    for _ in range(5):
        _ = model.predict_window(win)

    n_iters = 20
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = model.predict_window(win)
    mean_latency_ms = ((time.perf_counter() - t0) / n_iters) * 1000.0
    budget_ms = 15.0 if dev == "cuda" else 100.0
    assert mean_latency_ms < budget_ms, f"Latency {mean_latency_ms:.2f} ms exceeds {budget_ms} ms on {dev}!"
