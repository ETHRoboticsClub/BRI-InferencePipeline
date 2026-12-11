"""Zero-rclpy bridge between WaveFormer ONNX INT8 inference and hri_deployment ROS 2 messages."""

from __future__ import annotations

import dataclasses
import pathlib
import time
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from src.kinematics.udp_sender import UDPSender
from src.model.loader import (
    format_model_badge,
    load_waveformer_model,
    resolve_calibration_path,
    resolve_default_weights_path,
)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "src" / "params.yaml"

# Maps WaveFormer's 6 classes onto valid grips in hri_deployment/src/hand_ros/config/hand.yaml.
DEFAULT_WAVEFORMER_TO_HAND_GRIP_MAP: dict[str, str] = {
    "Relax": "rest",
    "Open": "open",
    "Close": "power",
    "Wave-In": "tripod",
    "Wave-Out": "point",
    "Pinch": "pinch",
}


@dataclasses.dataclass(frozen=True)
class GripPredictionResult:
    """Typed prediction snapshot matching hand_interfaces/msg/GripPrediction plus UDP controls."""

    grip: str
    grip_id: int
    confidence: float
    activity: float
    class_names: list[str]
    probabilities: list[float]
    intent_id: int
    intent_name: str
    angles_deg: np.ndarray
    controls_20: np.ndarray
    compute_ms: float


def _load_yaml_config(config_path: pathlib.Path) -> dict[str, Any]:
    resolved = config_path.resolve()
    if resolved.is_file():
        with open(resolved, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if isinstance(data, dict):
            return data
    return {
        "preprocessing": {"fs": 200, "channels": 8, "scale_divisor": 128.0, "hand_choice": "right", "remove_dc": True},
        "windowing": {"window_size": 100, "step": 10},
        "intent_control": {"transition_alpha": 0.35},
        "model": {"arch": "waveformer", "channels": 8, "targets": 15, "num_classes": 6, "prob_ema_alpha": 0.55},
    }


def _resolve_optional_file(
    path_val: str | pathlib.Path | None,
    project_root: pathlib.Path = PROJECT_ROOT,
) -> pathlib.Path | None:
    if path_val is None or str(path_val).strip() == "":
        return None
    p = pathlib.Path(path_val).expanduser()
    if p.is_file() or p.is_absolute():
        return p.resolve()
    rel = (project_root / p).resolve()
    return rel if rel.is_file() else p.resolve()


class WaveFormerRosAdapter:
    """Streaming 200 Hz -> N Hz adapter bridging WaveFormerONNXClassifier to GripPredictionResult."""

    def __init__(
        self,
        weights_path: str | pathlib.Path | None = None,
        calibration_path: str | pathlib.Path | None = None,
        config_path: str | pathlib.Path | None = None,
        threads: int = 4,
        fs: int = 200,
        rate_hz: float = 20.0,
        grip_map: Mapping[str, str] | None = None,
        udp_host: str | None = None,
        udp_port: int = 5005,
        project_root: pathlib.Path = PROJECT_ROOT,
    ) -> None:
        self.project_root = pathlib.Path(project_root)
        cfg_file = _resolve_optional_file(config_path, self.project_root) or (self.project_root / "src" / "params.yaml")
        self.cfg = _load_yaml_config(cfg_file)

        resolved_weights = _resolve_optional_file(weights_path, self.project_root)
        if resolved_weights is None:
            resolved_weights = resolve_default_weights_path(self.project_root)

        self.model, self.weights_path = load_waveformer_model(
            resolved_weights,
            cfg=self.cfg,
            intra_op_num_threads=int(threads),
            project_root=self.project_root,
        )
        self.badge = format_model_badge(self.weights_path, self.model)

        self.channels = int(getattr(self.model, "channels", 8))
        self.window_size = int(getattr(self.model, "window_size", 100))
        self.fs = max(1, int(fs))
        self.rate_hz = float(rate_hz)
        self.step_samples = max(1, int(round(self.fs / self.rate_hz)))

        self.grip_map: dict[str, str] = dict(DEFAULT_WAVEFORMER_TO_HAND_GRIP_MAP)
        if grip_map:
            self.grip_map.update({str(k): str(v) for k, v in grip_map.items()})

        self._explicit_calib_path = _resolve_optional_file(calibration_path, self.project_root)
        self.calibration_path = self._resolve_calib_file(self._explicit_calib_path)
        self.calib_loaded = False
        self.reload_calibration(self.calibration_path)

        # Warm up ORT session once before live EMG notifications begin arriving.
        _ = self.model.predict_intent_step(np.zeros((self.channels, self.window_size), dtype=np.float32))
        self.model.reset()

        self._raw_buf = np.zeros((self.channels, self.window_size), dtype=np.float32)
        self._samples_seen = 0
        self._since_last = 0

        self.udp_sender: UDPSender | None = UDPSender(host=str(udp_host), port=int(udp_port)) if udp_host else None

    def _resolve_calib_file(self, override: pathlib.Path | None = None) -> pathlib.Path:
        if override is not None:
            return override
        cand = resolve_calibration_path(self.weights_path, self.model)
        if cand.is_file():
            return cand
        alt = self.project_root / "models" / cand.name
        return alt if alt.is_file() else cand

    @property
    def mapped_class_names(self) -> list[str]:
        default_names = ("Relax", "Open", "Close", "Wave-In", "Wave-Out", "Pinch")
        raw_names = tuple(getattr(self.model, "class_names", default_names))
        return [self.grip_map.get(str(n), str(n).lower()) for n in raw_names]

    def reload_calibration(self, calibration_path: str | pathlib.Path | None = None) -> tuple[bool, str]:
        """Reload calibration JSON into the active WaveFormer model (or keep zero-shot)."""
        target = _resolve_optional_file(calibration_path, self.project_root) if calibration_path is not None else None
        if target is None:
            target = self._resolve_calib_file(self._explicit_calib_path)
        self.calibration_path = target

        if target.is_file() and hasattr(self.model, "load_calibration") and self.model.load_calibration(target):
            self.model.reset()
            self.calib_loaded = True
            return True, f"Loaded calibration from {target}"

        if hasattr(self.model, "_init_intent_calibration_state"):
            # Revert safely back to uncalibrated prior when calibration file is absent/incompatible.
            self.model._init_intent_calibration_state()
        self.model.reset()
        self.calib_loaded = False
        return False, f"Calibration file not loaded ({target}); running uncalibrated WaveFormer"

    def _compute_activity(self) -> float:
        if getattr(self.model, "is_user_calibrated", False) and hasattr(self.model, "_compute_rms_features"):
            _, _, u_rot, _, _, _ = self.model._compute_rms_features(self._raw_buf)
            return float(np.clip(np.mean(u_rot), 0.0, 2.0))
        centered = self._raw_buf - np.mean(self._raw_buf, axis=1, keepdims=True)
        rms = np.sqrt(np.mean(centered * centered, axis=1))
        scale_div = max(1.0, float(getattr(self.model, "scale_divisor", 128.0)))
        return float(np.mean(rms) / scale_div)

    def push_sample(self, sample_8: Sequence[float] | np.ndarray) -> GripPredictionResult | None:
        """Ingest one 8-channel EMG sample and emit a GripPredictionResult every `step_samples`."""
        arr = np.asarray(sample_8, dtype=np.float32).reshape(-1)
        if arr.size != self.channels:
            raise ValueError(f"Expected {self.channels}-channel sample, got size {arr.size}")

        self._raw_buf[:, :-1] = self._raw_buf[:, 1:]
        self._raw_buf[:, -1] = arr
        self._samples_seen += 1
        self._since_last += 1

        if self._samples_seen < self.window_size or self._since_last < self.step_samples:
            return None

        step_inc = self._since_last
        self._since_last = 0

        t0 = time.perf_counter()
        intent_id, intent_name, probs, angles_deg, controls = self.model.predict_intent_step(
            self._raw_buf,
            step_increment=step_inc,
            window_end_index=self._samples_seen - 1,
        )
        compute_ms = (time.perf_counter() - t0) * 1000.0

        if self.udp_sender is not None:
            self.udp_sender.send(controls)

        probs_list = [float(p) for p in np.asarray(probs, dtype=np.float32).reshape(-1)]
        idx = int(intent_id)
        confidence = probs_list[idx] if 0 <= idx < len(probs_list) else float(max(probs_list, default=0.0))
        class_names = self.mapped_class_names
        grip = self.grip_map.get(str(intent_name), str(intent_name).lower())

        return GripPredictionResult(
            grip=grip,
            grip_id=idx,
            confidence=float(confidence),
            activity=self._compute_activity(),
            class_names=class_names,
            probabilities=probs_list,
            intent_id=idx,
            intent_name=str(intent_name),
            angles_deg=np.asarray(angles_deg, dtype=np.float32),
            controls_20=np.asarray(controls, dtype=np.float32),
            compute_ms=float(compute_ms),
        )

    def close(self) -> None:
        if self.udp_sender is not None:
            self.udp_sender.close()
            self.udp_sender = None
