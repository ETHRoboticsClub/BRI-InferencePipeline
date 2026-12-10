"""Model exports for BRI-InferencePipeline (lazy-loaded so ONNX paths avoid importing PyTorch)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "BaseEMGModel",
    "Model",
    "WaveFormer",
    "WaveFormerClassifier",
    "WaveFormerONNXClassifier",
    "Waveformer_base",
    "build_model_from_config",
]


def __getattr__(name: str) -> Any:
    if name == "WaveFormerONNXClassifier":
        from src.model.waveformer_onnx import WaveFormerONNXClassifier

        return WaveFormerONNXClassifier
    if name == "BaseEMGModel":
        from src.model.base import BaseEMGModel

        return BaseEMGModel
    if name in ("Model", "build_model_from_config"):
        from src.model import model as _model_mod

        return getattr(_model_mod, name)
    if name in ("WaveFormer", "WaveFormerClassifier", "Waveformer_base"):
        from src.model import waveformer as _wf_mod

        return getattr(_wf_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
