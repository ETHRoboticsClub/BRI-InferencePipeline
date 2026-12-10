"""Pure ONNX Runtime WaveFormer 6-class classifier (zero PyTorch dependency for Pi 5)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import onnxruntime as ort

from src.kinematics.intent_mapping import CLASS_NAMES_6, IntentPoseMapper
from src.model.waveformer_calibration import WaveFormerCalibrationMixin


def _resolve_meta_path(onnx_path: Path, meta_path: str | Path | None) -> Path | None:
    if meta_path is not None:
        p = Path(meta_path)
        return p if p.is_file() else None
    stem_base = re.sub(r"_(fp32|int8)$", "", onnx_path.stem)
    candidates = [
        onnx_path.with_name(f"{stem_base}_meta.json"),
        onnx_path.with_name(f"{onnx_path.stem}_meta.json"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class WaveFormerONNXClassifier(WaveFormerCalibrationMixin):
    """Streaming WaveFormer 6-class classifier powered by ONNX Runtime CPU Execution Provider."""

    def __init__(
        self,
        onnx_path: str | Path,
        meta_path: str | Path | None = None,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        providers: Sequence[str] | None = None,
        channels: int | None = None,
        targets: int | None = None,
        window_size: int | None = None,
        num_classes: int | None = None,
        embed_dim: int | None = None,
        prob_ema_alpha: float | None = None,
        transition_alpha: float | None = None,
        scale_divisor: float | None = None,
        hand_choice: str | None = None,
        remove_dc: bool | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"WaveFormer ONNX model not found at: {self.onnx_path}")

        resolved_meta_path = _resolve_meta_path(self.onnx_path, meta_path)
        meta: dict[str, Any] = {}
        if resolved_meta_path is not None:
            meta = json.loads(resolved_meta_path.read_text(encoding="utf-8"))

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = max(1, int(intra_op_num_threads))
        opts.inter_op_num_threads = max(1, int(inter_op_num_threads))
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=list(providers or ["CPUExecutionProvider"]),
        )
        in_info = self.session.get_inputs()[0]
        out_infos = self.session.get_outputs()
        self._input_name: str = in_info.name
        self._logits_name: str = out_infos[0].name
        self._emb_name: str = out_infos[1].name

        in_shape = in_info.shape
        out_logits_shape = out_infos[0].shape
        out_emb_shape = out_infos[1].shape

        inferred_c = int(in_shape[2]) if len(in_shape) == 4 and isinstance(in_shape[2], int) else 8
        inferred_w = int(in_shape[3]) if len(in_shape) == 4 and isinstance(in_shape[3], int) else 200
        inferred_k = (
            int(out_logits_shape[1]) if len(out_logits_shape) == 2 and isinstance(out_logits_shape[1], int) else 6
        )
        inferred_d = int(out_emb_shape[1]) if len(out_emb_shape) == 2 and isinstance(out_emb_shape[1], int) else 256

        self.channels = int(channels if channels is not None else meta.get("channels", inferred_c))
        self.targets = int(targets if targets is not None else meta.get("targets", 15))
        self.window_size = int(window_size if window_size is not None else meta.get("window_size", inferred_w))
        self.num_classes = int(num_classes if num_classes is not None else meta.get("num_classes", inferred_k))
        self.embed_dim = int(embed_dim if embed_dim is not None else meta.get("embed_dim", inferred_d))

        self.scale_divisor = float(scale_divisor if scale_divisor is not None else meta.get("scale_divisor", 128.0))
        self.hand_choice = str(hand_choice if hand_choice is not None else meta.get("hand_choice", "right"))
        self.remove_dc = bool(remove_dc if remove_dc is not None else meta.get("remove_dc", True))
        self.prob_ema_alpha = float(prob_ema_alpha if prob_ema_alpha is not None else meta.get("prob_ema_alpha", 0.55))

        t_alpha = float(transition_alpha if transition_alpha is not None else meta.get("transition_alpha", 0.35))
        self.pose_mapper = IntentPoseMapper(params=params, transition_alpha=t_alpha)
        raw_names = meta.get("class_names", CLASS_NAMES_6)
        self.class_names = tuple(str(n) for n in raw_names[: self.num_classes])

        self._init_intent_calibration_state()

    def eval(self) -> WaveFormerONNXClassifier:
        return self

    def to(self, *args: Any, **kwargs: Any) -> WaveFormerONNXClassifier:
        _ = (args, kwargs)
        return self

    def _run_backbone_batch(self, x_nchw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(x_nchw, dtype=np.float32)
        logits_np, emb_np = self.session.run(
            [self._logits_name, self._emb_name],
            {self._input_name: arr},
        )
        return (
            np.asarray(logits_np, dtype=np.float32),
            np.asarray(emb_np, dtype=np.float32),
        )
