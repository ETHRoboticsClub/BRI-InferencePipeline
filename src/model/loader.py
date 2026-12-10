"""Unified torch-free WaveFormer model loader and per-architecture calibration resolver."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

DEFAULT_COMPACT_ONNX = Path("models/waveformer_pi5_compact_int8.onnx")
DEFAULT_BASE_PT = Path("models/best_model.pt")
_REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_default_weights_path(project_root: Path = _REPO_ROOT) -> Path:
    """Prefer the compressed Pi 5 ONNX INT8 model when available, falling back to PyTorch Base."""
    compact_cand = project_root / DEFAULT_COMPACT_ONNX
    if compact_cand.is_file():
        return compact_cand
    return project_root / DEFAULT_BASE_PT


def _resolve_weights_file(weights_path: str | Path | None, project_root: Path = _REPO_ROOT) -> Path:
    if weights_path is None or str(weights_path).strip() == "":
        return resolve_default_weights_path(project_root)
    cand = Path(weights_path)
    if cand.is_file() or cand.is_absolute():
        return cand
    rel_cand = project_root / cand
    return rel_cand if rel_cand.is_file() else cand


def load_waveformer_model(
    weights_path: str | Path | None = None,
    cfg: Mapping[str, Any] | None = None,
    intra_op_num_threads: int = 4,
    project_root: Path = _REPO_ROOT,
) -> tuple[Any, Path]:
    """Load either an ``.onnx`` WaveFormer via ONNX Runtime (torch-free) or a ``.pt`` PyTorch model."""
    resolved = _resolve_weights_file(weights_path, project_root=project_root)
    if resolved.suffix.lower() == ".onnx" and resolved.is_file():
        from src.model.waveformer_onnx import WaveFormerONNXClassifier

        model_cfg = cfg.get("model", {}) if isinstance(cfg, Mapping) else {}
        intent_cfg = cfg.get("intent_control", {}) if isinstance(cfg, Mapping) else {}
        prep_cfg = cfg.get("preprocessing", {}) if isinstance(cfg, Mapping) else {}
        model = WaveFormerONNXClassifier(
            onnx_path=resolved,
            intra_op_num_threads=int(intra_op_num_threads),
            prob_ema_alpha=float(model_cfg["prob_ema_alpha"]) if "prob_ema_alpha" in model_cfg else None,
            transition_alpha=float(intent_cfg["transition_alpha"]) if "transition_alpha" in intent_cfg else None,
            scale_divisor=float(prep_cfg["scale_divisor"]) if "scale_divisor" in prep_cfg else None,
            hand_choice=str(prep_cfg["hand_choice"]) if "hand_choice" in prep_cfg else None,
            remove_dc=bool(prep_cfg["remove_dc"]) if "remove_dc" in prep_cfg else None,
            params=cfg,
        )
        return model, resolved

    from src.model.model import build_model_from_config

    resolved_cfg = dict(cfg) if cfg is not None else {}
    model = build_model_from_config(resolved_cfg)
    if resolved.is_file():
        model.load_pretrained_weights(resolved, map_location="cpu")
    return model, resolved


def resolve_calibration_path(weights_path: str | Path, model: Any) -> Path:
    """Return a calibration JSON path compatible with the loaded model's embedding & window shape."""
    wp = Path(weights_path)
    embed_dim = int(getattr(model, "embed_dim", 256))
    window_size = int(getattr(model, "window_size", 200))
    if embed_dim == 256 and window_size == 200:
        return wp.parent / "waveformer_calibration.json"
    return wp.parent / f"waveformer_calib_d{embed_dim}_w{window_size}.json"


def format_model_badge(weights_path: str | Path, model: Any) -> str:
    """Build a concise human-readable HUD label for the active WaveFormer model."""
    wp = Path(weights_path)
    win_ms = int(round(int(getattr(model, "window_size", 200)) / 200.0 * 1000.0))
    embed_dim = int(getattr(model, "embed_dim", 256))
    is_compact = "compact" in wp.stem.lower() or embed_dim <= 128
    variant = "Compact" if is_compact else "Base"
    if wp.suffix.lower() == ".onnx":
        prec = "INT8" if "int8" in wp.stem.lower() else "FP32"
        return f"WaveFormer {variant} {prec} (ONNX, {win_ms}ms)"
    return f"WaveFormer {variant} (PyTorch, {win_ms}ms)"
