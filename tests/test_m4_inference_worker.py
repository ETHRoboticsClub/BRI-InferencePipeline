"""Unit and integration tests for the model-agnostic StreamingInferenceWorker."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import torch

from src.kinematics.udp_sender import UDPSender
from src.model import BaseEMGModel, Model
from src.preprocess import Preprocess
from src.stream.mock_myo import MockMyoStreamer
from src.stream.ring_buffer import EMGRingBuffer
from src.stream.worker import LatencyMonitor, StepResult, StreamingInferenceWorker
from tests.conftest import MockUDPReceiver


@pytest.fixture
def loaded_model() -> Model:
    model = Model(channels=8, targets=15, hidden=64)
    model.eval()
    return model


@pytest.fixture
def ring_buffer() -> EMGRingBuffer:
    return EMGRingBuffer(capacity=2000, channels=8)


def test_worker_initialization_defaults_and_buffers(loaded_model: Model, ring_buffer: EMGRingBuffer) -> None:
    worker = StreamingInferenceWorker(ring_buffer=ring_buffer, model=loaded_model)

    assert worker.channels == 8
    assert worker.window_size == 200
    assert worker.step_size == 20
    assert worker.fs == 200
    assert worker.cadence_hz == 10.0
    assert worker.steps_completed == 0
    assert worker.samples_processed == 0
    assert not worker.is_warmed_up
    assert worker.latest_angles is None
    assert worker.latest_controls is None
    assert not worker.is_alive()

    assert worker.raw_buffer.shape == (8, 200)
    assert worker.filtered_buffer.shape == (8, 200)
    assert np.all(worker.raw_buffer == 0.0)
    assert np.all(worker.filtered_buffer == 0.0)


def test_worker_initialization_custom_overrides(loaded_model: Model, ring_buffer: EMGRingBuffer) -> None:
    worker = StreamingInferenceWorker(
        ring_buffer=ring_buffer,
        model=loaded_model,
        window_size=160,
        step=10,
        fs=200,
        cadence_hz=20.0,
    )

    assert worker.window_size == 160
    assert worker.step_size == 10
    assert worker.cadence_hz == 20.0
    assert worker.raw_buffer.shape == (8, 160)
    assert worker.filtered_buffer.shape == (8, 160)


def test_worker_step_synchronous_execution(loaded_model: Model, ring_buffer: EMGRingBuffer) -> None:
    worker = StreamingInferenceWorker(ring_buffer=ring_buffer, model=loaded_model)

    chunk = np.random.randn(8, 20).astype(np.float32)
    ts = time.perf_counter() - np.arange(20, 0, -1) * 0.005

    result = worker.step(raw_chunk=chunk, timestamps=ts, transmit=False)

    assert isinstance(result, StepResult)
    assert result.angles.shape == (15,)
    assert result.controls.shape == (20,)
    assert 0.0 <= result.compute_latency_ms < 50.0
    assert result.transport_latency_ms >= 0.0
    assert np.all(result.controls >= 0.0) and np.all(result.controls <= 1.0)
    assert np.array_equal(result["angles"], result.angles)
    assert np.array_equal(result["controls"], result.controls)
    assert worker.steps_completed == 1
    assert worker.samples_processed == 20


def test_worker_accepts_custom_model_subclass(ring_buffer: EMGRingBuffer) -> None:
    """Verify any custom BaseEMGModel subclass works seamlessly inside StreamingInferenceWorker."""

    class ConstantAngleModel(BaseEMGModel):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((x.shape[0], 15), 90.0, device=x.device)

    worker = StreamingInferenceWorker(ring_buffer=ring_buffer, model=ConstantAngleModel(), pace_loop=False)
    chunk = np.random.randn(8, 20).astype(np.float32)
    res = worker.step(raw_chunk=chunk, transmit=False)
    np.testing.assert_allclose(res.angles, 90.0, atol=1e-4)


def test_rolling_raw_buffer_and_filter_continuity(ring_buffer: EMGRingBuffer) -> None:
    class DummyModel(BaseEMGModel):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((x.shape[0], 15), 120.0, device=x.device)

    prep = Preprocess(fs=200, bandpass=[15, 95], notch=50, channels=8)
    worker = StreamingInferenceWorker(
        ring_buffer=ring_buffer,
        model=DummyModel(window_size=60),
        preprocessor=prep,
        window_size=60,
        step=20,
    )

    for val in (1.0, 2.0, 3.0):
        worker.step(raw_chunk=np.full((8, 20), val, dtype=np.float32), transmit=False)

    buf = worker.raw_buffer
    assert np.all(buf[:, :20] == 1.0)
    assert np.all(buf[:, 20:40] == 2.0)
    assert np.all(buf[:, 40:60] == 3.0)
    assert not np.all(prep.zi_notch == 0.0)
    assert not np.all(prep.zi_bandpass == 0.0)


def test_latency_monitor_metrics_and_thresholds(loaded_model: Model, ring_buffer: EMGRingBuffer) -> None:
    worker = StreamingInferenceWorker(ring_buffer=ring_buffer, model=loaded_model)

    for _ in range(30):
        chunk = np.random.randn(8, 20).astype(np.float32)
        worker.step(raw_chunk=chunk, transmit=False)

    stats = worker.get_latency_stats()
    comp = stats["compute"]
    assert comp["count"] == 30.0
    assert comp["mean"] < 20.0
    assert worker.mean_compute_latency_ms == comp["mean"]
    assert worker.p95_compute_latency_ms == comp["p95"]

    standalone_mon = LatencyMonitor()
    standalone_mon.record(1.5, 2.5)
    assert standalone_mon.mean_compute_ms == 1.5
    assert standalone_mon.mean_transport_ms == 2.5


def test_worker_thread_lifecycle(loaded_model: Model, ring_buffer: EMGRingBuffer) -> None:
    worker = StreamingInferenceWorker(ring_buffer=ring_buffer, model=loaded_model)
    assert not worker.is_alive()
    worker.start()
    assert worker.is_alive()
    worker.stop(timeout=1.0)
    assert not worker.is_alive()

    with StreamingInferenceWorker(ring_buffer=ring_buffer, model=loaded_model) as ctx_worker:
        assert ctx_worker.is_alive()
    assert not ctx_worker.is_alive()


def test_10hz_loop_execution_cadence(loaded_model: Model, ring_buffer: EMGRingBuffer) -> None:
    worker = StreamingInferenceWorker(ring_buffer=ring_buffer, model=loaded_model, pace_loop=True)
    ring_buffer.push_chunk(np.random.randn(8, 100).astype(np.float32))

    t0 = time.perf_counter()
    worker.start()
    while worker.steps_completed < 5 and (time.perf_counter() - t0) < 2.0:
        time.sleep(0.02)
    elapsed = time.perf_counter() - t0
    worker.stop(timeout=1.0)

    assert worker.steps_completed >= 5
    assert 0.35 <= elapsed <= 0.85


def test_end_to_end_streaming_mock_streamer_and_udp(loaded_model: Model, ring_buffer: EMGRingBuffer) -> None:
    receiver = MockUDPReceiver()
    sender = UDPSender(host="127.0.0.1", port=receiver.port)
    streamer = MockMyoStreamer(destination=ring_buffer, sample_rate=200.0, packet_mode=False)
    worker = StreamingInferenceWorker(
        ring_buffer=ring_buffer,
        model=loaded_model,
        udp_sender=sender,
        pace_loop=True,
    )

    packets_received = []
    try:
        streamer.start()
        worker.start()
        t_deadline = time.perf_counter() + 1.2
        while time.perf_counter() < t_deadline:
            try:
                pkt = receiver.recv_packet(timeout=0.3)
                packets_received.append(pkt)
            except Exception:
                continue
    finally:
        worker.stop(timeout=1.0)
        streamer.stop(timeout=1.0)
        sender.close()
        receiver.close()

    assert len(packets_received) >= 6
    for pkt in packets_received:
        assert len(pkt) == 80
        ctrls = np.array(receiver.unpack_packet(pkt), dtype=np.float32)
        assert ctrls.shape == (20,)
        assert np.all((ctrls >= 0.0) & (ctrls <= 1.0))


def test_worker_warmup_and_reset(loaded_model: Model, ring_buffer: EMGRingBuffer) -> None:
    worker = StreamingInferenceWorker(ring_buffer=ring_buffer, model=loaded_model)
    data = np.random.randn(8, 200).astype(np.float32)
    worker.warmup(initial_emg=data)
    assert worker.is_warmed_up
    assert worker.steps_completed == 10

    worker.reset()
    assert worker.steps_completed == 0
    assert not worker.is_warmed_up
    assert np.all(worker.raw_buffer == 0.0)


def test_worker_waveformer_intent_step(loaded_model: Model, ring_buffer: EMGRingBuffer) -> None:
    worker = StreamingInferenceWorker(ring_buffer=ring_buffer, model=loaded_model)
    chunk = np.random.randn(8, 20).astype(np.float32)
    res = worker.step(raw_chunk=chunk, transmit=False)

    assert 0 <= res.intent_id < 6
    assert res.intent_name in {"Relax", "Open", "Close", "Wave-In", "Wave-Out", "Pinch"}
    assert res.class_probs is not None and res.class_probs.shape == (6,)
    assert np.isclose(np.sum(res.class_probs), 1.0, atol=1e-5)
    assert worker.latest_intent_id == res.intent_id
    assert worker.latest_intent_name == res.intent_name
    assert worker.latest_class_probs is not None


def test_worker_invalid_input_and_channel_calibration(loaded_model: Model, ring_buffer: EMGRingBuffer) -> None:
    worker = StreamingInferenceWorker(ring_buffer=ring_buffer, model=loaded_model, pace_loop=False)

    with pytest.raises(ValueError):
        worker.step(raw_chunk=np.random.randn(4, 20))

    with pytest.raises(TimeoutError):
        worker.step(pop_timeout=0.05)

    rng = np.random.default_rng(123)
    open_raw = rng.standard_normal((8, 400)).astype(np.float32)
    open_raw[2] *= 20.0
    fist_raw = rng.standard_normal((8, 400)).astype(np.float32)
    fist_raw[6] *= 25.0

    summary = worker.calibrate_guided(open_raw, fist_raw)
    assert summary["extensor_pod"] == 3
    assert summary["flexor_pod"] == 7
    assert worker.is_calibrated


def test_waveformer_6class_user_calibration_and_roundtrip(tmp_path: Path) -> None:
    """Verify 6-class WaveFormer user calibration adapts rotation/scaling and saves/reloads cleanly."""
    rng = np.random.default_rng(7)
    t_ax = np.arange(360, dtype=np.float32) / 200.0

    def _make_seg(ch_amps: list[float]) -> np.ndarray:
        seg = rng.normal(0.0, 0.8, size=(8, 360)).astype(np.float32)
        for ch, amp in enumerate(ch_amps):
            seg[ch] += amp * np.sin(2.0 * np.pi * (35.0 + 4.0 * ch) * t_ax)
        return seg

    class_segments = {
        0: _make_seg([8.0, 4.0, 1.5, 1.5, 1.5, 2.0, 2.0, 5.0]),
        1: _make_seg([36.0, 14.0, 4.0, 4.0, 5.0, 12.0, 6.0, 24.0]),
        2: _make_seg([14.0, 16.0, 7.0, 14.0, 19.0, 11.0, 22.0, 22.0]),
        3: _make_seg([12.0, 18.0, 6.0, 8.0, 12.0, 24.0, 26.0, 14.0]),
        4: _make_seg([38.0, 10.0, 3.0, 4.0, 5.0, 8.0, 6.0, 28.0]),
        5: _make_seg([28.0, 12.0, 5.0, 8.0, 14.0, 10.0, 12.0, 18.0]),
    }

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Model(channels=8, targets=15, num_classes=6, window_size=200).to(dev)
    rb = EMGRingBuffer(capacity=1000, channels=8)
    worker = StreamingInferenceWorker(ring_buffer=rb, model=model, device=dev)

    calib_file = tmp_path / "waveformer_calibration.json"
    info = worker.calibrate_guided_6class(class_segments, save_path=calib_file)
    assert model.is_user_calibrated
    assert calib_file.is_file()
    assert len(info["channel_perm"]) == 8
    assert info["calibrated_classes"] == [0, 1, 2, 3, 4, 5]

    worker.reset()
    rest_seg = class_segments[0]
    for s in range(0, 220, 20):
        res_r = worker.step(raw_chunk=rest_seg[:, s : s + 20], transmit=False)
    assert res_r.intent_id == 0

    fist_seg = class_segments[2]
    for s in range(0, 260, 20):
        res_f = worker.step(raw_chunk=fist_seg[:, s : s + 20], transmit=False)
    assert res_f.intent_id == 2

    model2 = Model(channels=8, targets=15, num_classes=6, window_size=200).to(dev)
    assert model2.load_calibration(calib_file)
    assert model2.is_user_calibrated
    assert model2.calib_prototypes is not None and model2.calib_prototypes.shape[0] == 6


def test_worker_drop_backlog_drains_stale_queue_in_one_step(loaded_model: Model) -> None:
    """Verify drop_backlog=True drains a ~4 s backlog in a single step with live transport latency."""
    rb = EMGRingBuffer(capacity=2000, channels=8)
    worker = StreamingInferenceWorker(
        ring_buffer=rb,
        model=loaded_model,
        pace_loop=False,
        drop_backlog=True,
    )
    backlog = np.arange(800, dtype=np.float32)[None, :].repeat(8, axis=0)
    rb.push_chunk(backlog)
    res = worker.step(pop_timeout=0.2, transmit=False)

    assert len(rb) == 0
    assert rb.history_len == 800
    assert worker.samples_processed == 800
    assert res.transport_latency_ms < 100.0
    np.testing.assert_array_equal(worker.raw_buffer, backlog[:, -200:])
