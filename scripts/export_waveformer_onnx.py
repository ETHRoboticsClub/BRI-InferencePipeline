#!/usr/bin/env python3
"""Export a trained WaveFormer checkpoint to FP32/INT8 ONNX and optional slim weights."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kinematics.intent_mapping import CLASS_NAMES_6  # noqa: E402
from src.model.waveformer import WaveFormer, WaveFormerClassifier  # noqa: E402


class _WaveFormerONNXWrapper(nn.Module):
    """Thin wrapper exposing ``(emg) -> (logits, embedding)`` for ONNX export."""

    def __init__(self, backbone: WaveFormer) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, emg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.backbone.forward_with_embedding(emg)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a.reshape(-1), b.reshape(-1)) / (na * nb))


def export_waveformer_to_onnx(
    checkpoint_path: str | Path,
    out_dir: str | Path = "models",
    prefix: str = "waveformer_base",
    opset: int = 17,
    slim_pt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load a WaveFormer ``.pt`` checkpoint, export FP32 & INT8 ONNX, and verify parity."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    clf = WaveFormerClassifier()
    ckpt = clf.load_pretrained_weights(ckpt_path, map_location="cpu")
    clf.eval()
    args_dict = dict(ckpt.get("args_dict", {})) if isinstance(ckpt, dict) else {}

    if slim_pt_path is not None:
        slim_path = Path(slim_pt_path)
        slim_path.parent.mkdir(parents=True, exist_ok=True)
        slim_payload: dict[str, Any] = {
            "arch": "waveformer",
            "model_state_dict": clf.backbone.state_dict(),
            "model_info": {},
            "args_dict": args_dict,
            "class_names": list(CLASS_NAMES_6[: clf.num_classes]),
            "epoch": int(ckpt.get("epoch", 0)) if isinstance(ckpt, dict) else 0,
            "best_score": float(ckpt.get("best_score", 0.0)) if isinstance(ckpt, dict) else 0.0,
            "metrics": dict(ckpt.get("metrics", {})) if isinstance(ckpt, dict) else {},
        }
        torch.save(slim_payload, slim_path)

    folded_backbone = clf.backbone.export_folded_copy().cpu().eval()
    wrapper = _WaveFormerONNXWrapper(folded_backbone).eval()

    c_ch = int(folded_backbone.channels)
    w_len = int(folded_backbone.window_size)
    dummy_in = torch.randn(1, 1, c_ch, w_len, dtype=torch.float32)

    fp32_path = out_root / f"{prefix}_fp32.onnx"
    int8_path = out_root / f"{prefix}_int8.onnx"
    meta_path = out_root / f"{prefix}_meta.json"

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_in,),
            str(fp32_path),
            dynamo=False,
            export_params=True,
            opset_version=int(opset),
            do_constant_folding=True,
            input_names=["emg"],
            output_names=["logits", "embedding"],
            dynamic_axes={
                "emg": {0: "batch"},
                "logits": {0: "batch"},
                "embedding": {0: "batch"},
            },
        )

    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    # Verify parity across B=1 and B=4 against PyTorch FP32
    rng = np.random.default_rng(12345)
    test_np_1 = rng.normal(0.0, 0.25, size=(1, 1, c_ch, w_len)).astype(np.float32)
    test_np_4 = rng.normal(0.0, 0.25, size=(4, 1, c_ch, w_len)).astype(np.float32)

    with torch.no_grad():
        pt_l1, pt_e1 = folded_backbone.forward_with_embedding(torch.from_numpy(test_np_1))
        pt_l4, pt_e4 = folded_backbone.forward_with_embedding(torch.from_numpy(test_np_4))
        pt_l1_np, pt_e1_np = pt_l1.numpy(), pt_e1.numpy()
        pt_l4_np, pt_e4_np = pt_l4.numpy(), pt_e4.numpy()

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    fp32_l1, fp32_e1 = sess_fp32.run(["logits", "embedding"], {"emg": test_np_1})
    fp32_l4, fp32_e4 = sess_fp32.run(["logits", "embedding"], {"emg": test_np_4})

    fp32_logits_diff = float(
        max(np.max(np.abs(fp32_l1 - pt_l1_np)), np.max(np.abs(fp32_l4 - pt_l4_np)))
    )
    fp32_emb_diff = float(
        max(np.max(np.abs(fp32_e1 - pt_e1_np)), np.max(np.abs(fp32_e4 - pt_e4_np)))
    )
    if fp32_logits_diff >= 1e-4 or fp32_emb_diff >= 1e-4:
        raise RuntimeError(
            f"ONNX FP32 parity check failed: logits_diff={fp32_logits_diff:.2e}, emb_diff={fp32_emb_diff:.2e}"
        )

    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    int8_l1, int8_e1 = sess_int8.run(["logits", "embedding"], {"emg": test_np_1})
    int8_l4, int8_e4 = sess_int8.run(["logits", "embedding"], {"emg": test_np_4})
    emb_cos_list = [_cosine_sim(pt_e1_np[0], int8_e1[0])] + [
        _cosine_sim(pt_e4_np[i], int8_e4[i]) for i in range(4)
    ]
    min_int8_cos = float(min(emb_cos_list))
    if min_int8_cos <= 0.998:
        raise RuntimeError(f"ONNX INT8 embedding cosine similarity too low: min={min_int8_cos:.5f}")

    meta: dict[str, Any] = {
        "version": 1,
        "arch": "waveformer",
        "channels": int(clf.channels),
        "targets": int(clf.targets),
        "num_classes": int(clf.num_classes),
        "window_size": int(clf.window_size),
        "patch_size": [int(folded_backbone.patch_size[0]), int(folded_backbone.patch_size[1])],
        "embed_dim": int(folded_backbone.embed_dim),
        "scale_divisor": float(clf.scale_divisor),
        "hand_choice": str(clf.hand_choice),
        "remove_dc": bool(clf.remove_dc),
        "class_names": list(clf.class_names),
        "prob_ema_alpha": float(clf.prob_ema_alpha),
        "transition_alpha": float(clf.pose_mapper.transition_alpha),
        "fp32_onnx": fp32_path.name,
        "int8_onnx": int8_path.name,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "fp32_path": str(fp32_path),
        "fp32_mb": round(fp32_path.stat().st_size / 1e6, 3),
        "int8_path": str(int8_path),
        "int8_mb": round(int8_path.stat().st_size / 1e6, 3),
        "meta_path": str(meta_path),
        "slim_pt_path": str(slim_pt_path) if slim_pt_path is not None else None,
        "slim_pt_mb": round(Path(slim_pt_path).stat().st_size / 1e6, 3) if slim_pt_path is not None else None,
        "fp32_logits_max_abs_diff": fp32_logits_diff,
        "fp32_emb_max_abs_diff": fp32_emb_diff,
        "int8_min_emb_cos_sim": min_int8_cos,
        "int8_logits_max_abs_diff": float(
            max(np.max(np.abs(int8_l1 - pt_l1_np)), np.max(np.abs(int8_l4 - pt_l4_np)))
        ),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export WaveFormer checkpoint to ONNX FP32/INT8")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--prefix", type=str, default="waveformer_base")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--slim-pt", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = export_waveformer_to_onnx(
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
        prefix=args.prefix,
        opset=args.opset,
        slim_pt_path=args.slim_pt,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
