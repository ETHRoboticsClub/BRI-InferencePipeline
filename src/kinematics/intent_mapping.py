"""6-class discrete WaveFormer intent -> 15-DOF hand angles and 20-DOF MuJoCo Shadow Hand pose mapper."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

CLASS_NAMES_6: tuple[str, ...] = (
    "Relax",
    "Open",
    "Close",
    "Wave-In",
    "Wave-Out",
    "Pinch",
)

CANONICAL_CLASS_ANGLES_DEG: dict[str, np.ndarray] = {
    "Relax": np.array(
        [155.0, 165.0, 165.0, 155.0, 155.0, 165.0, 152.0, 152.0, 165.0, 150.0, 150.0, 165.0, 148.0, 150.0, 165.0],
        dtype=np.float32,
    ),
    "Open": np.full(15, 180.0, dtype=np.float32),
    "Close": np.array(
        [110.0, 95.0, 95.0, 90.0, 70.0, 90.0, 90.0, 70.0, 90.0, 90.0, 70.0, 90.0, 90.0, 70.0, 90.0],
        dtype=np.float32,
    ),
    "Wave-In": np.array(
        [155.0, 165.0, 165.0, 155.0, 155.0, 165.0, 152.0, 152.0, 165.0, 150.0, 150.0, 165.0, 148.0, 150.0, 165.0],
        dtype=np.float32,
    ),
    "Wave-Out": np.array(
        [155.0, 165.0, 165.0, 155.0, 155.0, 165.0, 152.0, 152.0, 165.0, 150.0, 150.0, 165.0, 148.0, 150.0, 165.0],
        dtype=np.float32,
    ),
    "Pinch": np.array(
        [118.5, 165.6, 175.4, 153.5, 97.6, 140.8, 175.0, 175.0, 175.0, 175.0, 175.0, 175.0, 175.0, 175.0, 175.0],
        dtype=np.float32,
    ),
}

# MuJoCo Shadow Hand actuator layout: ctrl[0]=wrj2, ctrl[1]=wrj1
WRIST_OVERRIDES: dict[str, dict[str, float]] = {
    "Relax": {"wrj2": 0.750, "wrj1": 0.588},
    "Open": {"wrj2": 0.750, "wrj1": 0.588},
    "Close": {"wrj2": 0.750, "wrj1": 0.588},
    "Wave-In": {"wrj2": 0.750, "wrj1": 0.900},
    "Wave-Out": {"wrj2": 0.750, "wrj1": 0.200},
    "Pinch": {"wrj2": 0.750, "wrj1": 0.588},
}


def resolve_intent_name(
    intent: int | str,
    class_names: Sequence[str] = CLASS_NAMES_6,
) -> tuple[int, str]:
    """Normalize integer class ID or label name into ``(intent_id, canonical_name)``."""
    names = list(class_names) if class_names else list(CLASS_NAMES_6)
    if isinstance(intent, (int, np.integer)):
        idx = int(intent)
        if idx < 0 or idx >= len(names):
            raise ValueError(f"Intent class index {idx} out of range [0, {len(names) - 1}]")
        return idx, str(names[idx])

    norm_map = {n.lower().replace("-", "").replace("_", "").replace(" ", ""): (i, n) for i, n in enumerate(names)}
    key = str(intent).strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    if key in norm_map:
        return norm_map[key]
    raise ValueError(f"Unknown intent class {intent!r}; expected one of {names}")


def _get_intent_cfg(params: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if not params:
        return {}
    cfg = params.get("intent_control", {})
    return cfg if isinstance(cfg, Mapping) else {}


def _get_wrist_target(intent_name: str, params: Mapping[str, Any] | None = None) -> np.ndarray:
    cfg = _get_intent_cfg(params)
    overrides = cfg.get("wrist_overrides", {}) if isinstance(cfg.get("wrist_overrides"), Mapping) else {}
    entry = overrides.get(intent_name) or WRIST_OVERRIDES.get(intent_name) or {"wrj2": 0.750, "wrj1": 0.588}
    return np.array([float(entry.get("wrj2", 0.750)), float(entry.get("wrj1", 0.588))], dtype=np.float32)


def intent_to_angles(
    intent: int | str,
    params: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Return canonical 15-DOF Shadow Hand joint angles in degrees for a 6-class intent."""
    cfg = _get_intent_cfg(params)
    class_names = cfg.get("class_names", CLASS_NAMES_6)
    _, name = resolve_intent_name(intent, class_names=class_names)

    custom_angles = cfg.get("canonical_angles_deg", {})
    if isinstance(custom_angles, Mapping) and name in custom_angles:
        angles = np.asarray(custom_angles[name], dtype=np.float32)
    else:
        angles = CANONICAL_CLASS_ANGLES_DEG[name].copy()
    return np.clip(angles.reshape(15), 0.0, 180.0).astype(np.float32, copy=False)


def intent_to_controls(
    intent: int | str,
    angles_deg: np.ndarray | None = None,
    params: Mapping[str, Any] | None = None,
    wrist_override: np.ndarray | None = None,
) -> np.ndarray:
    """Map discrete intent and/or 15-DOF joint angles into normalized 20-DOF MuJoCo controls."""
    from src.kinematics.mapping import map_angles_to_controls

    cfg = _get_intent_cfg(params)
    class_names = cfg.get("class_names", CLASS_NAMES_6)
    _, name = resolve_intent_name(intent, class_names=class_names)

    target_angles = (
        np.asarray(angles_deg, dtype=np.float32).reshape(15)
        if angles_deg is not None
        else intent_to_angles(name, params=params)
    )
    controls = map_angles_to_controls(
        target_angles, params=dict(params) if params is not None else {}
    ).copy()

    wrist = wrist_override if wrist_override is not None else _get_wrist_target(name, params=params)
    controls[0] = np.clip(float(wrist[0]), 0.0, 1.0)
    controls[1] = np.clip(float(wrist[1]), 0.0, 1.0)
    return controls.astype(np.float32, copy=False)


class IntentPoseMapper:
    """Stateful EMA-damped 6-class discrete intent -> 15-DOF angles / 20-DOF controls mapper."""

    def __init__(
        self,
        params: Mapping[str, Any] | None = None,
        transition_alpha: float | None = None,
    ) -> None:
        self.params: dict[str, Any] = dict(params) if params is not None else {}
        cfg = _get_intent_cfg(self.params)
        alpha = float(transition_alpha if transition_alpha is not None else cfg.get("transition_alpha", 0.35))
        self.transition_alpha = float(np.clip(alpha, 0.01, 1.0))
        self.class_names: tuple[str, ...] = tuple(cfg.get("class_names", CLASS_NAMES_6))
        self._smoothed_angles: np.ndarray | None = None
        self._smoothed_wrist: np.ndarray | None = None

    def reset(self) -> None:
        self._smoothed_angles = None
        self._smoothed_wrist = None

    def step(self, intent: int | str) -> tuple[np.ndarray, np.ndarray]:
        """Advance mapper one tick toward target pose of ``intent`` and return ``(angles_15, controls_20)``."""
        _, name = resolve_intent_name(intent, class_names=self.class_names)
        target_angles = intent_to_angles(name, params=self.params)
        target_wrist = _get_wrist_target(name, params=self.params)

        if self._smoothed_angles is None or self._smoothed_wrist is None:
            self._smoothed_angles = target_angles.copy()
            self._smoothed_wrist = target_wrist.copy()
        else:
            a = self.transition_alpha
            self._smoothed_angles = (a * target_angles + (1.0 - a) * self._smoothed_angles).astype(np.float32)
            self._smoothed_wrist = (a * target_wrist + (1.0 - a) * self._smoothed_wrist).astype(np.float32)

        angles_out = np.clip(self._smoothed_angles.copy(), 0.0, 180.0).astype(np.float32)
        controls_out = intent_to_controls(
            name,
            angles_deg=angles_out,
            params=self.params,
            wrist_override=self._smoothed_wrist,
        )
        return angles_out, controls_out
