"""Primary EMG model export for BRI-InferencePipeline (WaveFormer 6-class classifier)."""

from __future__ import annotations

from typing import Any, Mapping

from src.model.base import BaseEMGModel
from src.model.reactemg import Any2Any_Model, LookaheadLogitAggregator, ReactEMGClassifier
from src.model.waveformer import WaveFormer, Waveformer_base, WaveFormerClassifier


def build_model_from_config(cfg: Mapping[str, Any]) -> BaseEMGModel:
    """Construct WaveFormerClassifier (default) or legacy ReactEMGClassifier from params dict."""
    prep_cfg = cfg.get("preprocessing", {})
    win_cfg = cfg.get("windowing", {})
    model_cfg = cfg.get("model", {})
    intent_cfg = cfg.get("intent_control", {})

    arch = str(model_cfg.get("arch", "waveformer")).lower()
    channels = int(prep_cfg.get("channels", model_cfg.get("channels", 8)))
    targets = int(model_cfg.get("targets", 15))
    num_classes = int(model_cfg.get("num_classes", 6))

    if arch == "reactemg":
        window_size = int(win_cfg.get("total_window", model_cfg.get("window_size", 600)))
        return ReactEMGClassifier(
            channels=channels,
            targets=targets,
            window_size=window_size,
            num_classes=num_classes,
            embedding_dim=int(model_cfg.get("embedding_dim", 128)),
            nhead=int(model_cfg.get("nhead", 4)),
            num_layers=int(model_cfg.get("num_layers", 2)),
            dropout=float(model_cfg.get("dropout", 0.15)),
            activation=str(model_cfg.get("activation", "gelu")),
            embedding_method=str(model_cfg.get("embedding_method", "linear_projection")),
            mask_alignment=str(model_cfg.get("mask_alignment", "aligned")),
            share_pe=bool(model_cfg.get("share_pe", True)),
            use_input_layernorm=bool(model_cfg.get("use_input_layernorm", True)),
            lookahead=int(win_cfg.get("lookahead", 50)),
            step_size=int(win_cfg.get("step", 20)),
            inference_stride=win_cfg.get("inference_stride"),
            maj_vote_range=str(win_cfg.get("maj_vote_range", "future")),
            likelihood_format=str(win_cfg.get("likelihood_format", "probs")),
            weight_max_factor=float(win_cfg.get("weight_max_factor", 1.5)),
            weighting_method=str(win_cfg.get("weighting_method", "linear")),
            transition_alpha=float(intent_cfg.get("transition_alpha", 0.35)),
            median_filter_size=int(prep_cfg.get("median_filter_size", 3)),
            medfilt_order=str(prep_cfg.get("medfilt_order", "before_rec")),
            scale_divisor=float(prep_cfg.get("scale_divisor", 128.0)),
            hand_choice=str(prep_cfg.get("hand_choice", "right")),
            params=cfg,
        )

    patch_raw = model_cfg.get("patch_size", [1, 20])
    window_size = int(win_cfg.get("total_window", model_cfg.get("window_size", 200)))
    return WaveFormerClassifier(
        channels=channels,
        targets=targets,
        window_size=window_size,
        num_classes=num_classes,
        patch_size=(int(patch_raw[0]), int(patch_raw[1])),
        input_channels=int(model_cfg.get("input_channels", 1)),
        embed_dim=int(model_cfg.get("embed_dim", 256)),
        depth=int(model_cfg.get("depth", 6)),
        num_heads=int(model_cfg.get("num_heads", 8)),
        mlp_ratio=float(model_cfg.get("mlp_ratio", 2.0)),
        wt_levels=int(model_cfg.get("wt_levels", 3)),
        wt_type=str(model_cfg.get("wt_type", "db1")),
        wt_kernel_size=int(model_cfg.get("wt_kernel_size", 3)),
        highfreq_dropout=float(model_cfg.get("highfreq_dropout", 0.1)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        drop_path=float(model_cfg.get("drop_path", 0.1)),
        prob_ema_alpha=float(model_cfg.get("prob_ema_alpha", 0.55)),
        transition_alpha=float(intent_cfg.get("transition_alpha", 0.35)),
        scale_divisor=float(prep_cfg.get("scale_divisor", 128.0)),
        hand_choice=str(prep_cfg.get("hand_choice", "right")),
        remove_dc=bool(prep_cfg.get("remove_dc", True)),
        params=cfg,
    )


Model = WaveFormerClassifier

__all__ = [
    "Any2Any_Model",
    "BaseEMGModel",
    "LookaheadLogitAggregator",
    "Model",
    "ReactEMGClassifier",
    "WaveFormer",
    "WaveFormerClassifier",
    "Waveformer_base",
    "build_model_from_config",
]
