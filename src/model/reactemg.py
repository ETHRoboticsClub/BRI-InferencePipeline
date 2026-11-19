"""ReactEMG (Any2Any_Model) 6-class classifier and smoothed look-ahead inference wrapper."""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from src.kinematics.intent_mapping import CLASS_NAMES_6, IntentPoseMapper, intent_to_angles
from src.model.base import BaseEMGModel
from src.preprocess import preprocess_reactemg_window


def _get_clones(module: nn.Module, count: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(module) for _ in range(count)])


class Any2Any_Model(nn.Module):
    """ReactEMG masked multimodal Transformer encoder (roamlab/reactemg compatible)."""

    def __init__(
        self,
        embedding_dim: int = 128,
        nhead: int = 4,
        dropout: float = 0.15,
        activation: str = "gelu",
        num_layers: int = 2,
        window_size: int = 600,
        embedding_method: str = "linear_projection",
        mask_alignment: str = "aligned",
        share_pe: bool = True,
        tie_weight: bool = False,
        use_input_layernorm: bool = True,
        num_classes: int = 6,
        output_reduction_method: str = "none",
        chunk_size: int = 0,
        channels: int = 8,
    ) -> None:
        super().__init__()

        self.embedding_dim = int(embedding_dim)
        self.nhead = int(nhead)
        self.dropout = float(dropout)
        self.activation = str(activation)
        self.num_layers = int(num_layers)
        self.window_size = int(window_size)
        self.embedding_method = str(embedding_method)
        self.mask_alignment = str(mask_alignment)
        self.share_pe = bool(share_pe)
        self.tie_weight = bool(tie_weight)
        self.use_input_layernorm = bool(use_input_layernorm)
        self.num_classes = int(num_classes)
        self.action_vocab_size = self.num_classes + 1
        self.output_reduction_method = str(output_reduction_method)
        self.chunk_size = int(chunk_size)
        self.channels = int(channels)

        self.action_embedding = nn.Embedding(self.action_vocab_size, self.embedding_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embedding_dim,
            nhead=self.nhead,
            dim_feedforward=self.embedding_dim * 4,
            dropout=self.dropout,
            activation=self.activation,
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_layers,
            enable_nested_tensor=False,
        )

        self.emg_modality_specific_embedding = nn.ParameterDict(
            {"emg_id_embedding": nn.Parameter(torch.randn(1, 1, self.embedding_dim))}
        )
        self.action_modality_specific_embedding = nn.Parameter(torch.randn(1, 1, self.embedding_dim))

        self.emg_positional_encoding = nn.Parameter(torch.randn(1, self.window_size, self.embedding_dim))
        if self.share_pe:
            self.action_positional_encoding = self.emg_positional_encoding
        else:
            self.action_positional_encoding = nn.Parameter(torch.randn(1, self.window_size, self.embedding_dim))

        if self.embedding_method != "linear_projection":
            raise ValueError(f"Unsupported embedding_method: {self.embedding_method!r}")

        self.emg_embedding = nn.Conv1d(
            in_channels=self.channels, out_channels=self.embedding_dim, kernel_size=1
        )
        self.linear_projection_learnable_mask = nn.Parameter(torch.randn(1, self.embedding_dim, 1))
        self.emg_output_projection = nn.Conv1d(
            in_channels=self.embedding_dim, out_channels=self.channels, kernel_size=1
        )
        self.emg_in_layer_norm = nn.LayerNorm(self.embedding_dim)

        if self.output_reduction_method == "none":
            self.action_output_projection = nn.Linear(self.embedding_dim, self.action_vocab_size)
        elif self.output_reduction_method == "pooling":
            if self.chunk_size <= 0 or self.window_size % self.chunk_size != 0:
                raise ValueError(f"window_size ({self.window_size}) must be divisible by chunk_size ({self.chunk_size})")
            self.action_output_projection = nn.Linear(self.embedding_dim, self.action_vocab_size)
        elif self.output_reduction_method == "learned":
            if self.chunk_size <= 0 or self.window_size % self.chunk_size != 0:
                raise ValueError(f"window_size ({self.window_size}) must be divisible by chunk_size ({self.chunk_size})")
            self.chunk_aggregator = nn.Linear(self.embedding_dim * self.chunk_size, self.embedding_dim)
            self.action_output_projection = nn.Linear(self.embedding_dim, self.action_vocab_size)
        else:
            raise ValueError(f"Unknown output_reduction_method: {self.output_reduction_method!r}")

        if self.tie_weight:
            self.action_output_projection.weight = self.action_embedding.weight

        _ = _get_clones

    def _reduce_sequence_by_pooling(self, x: torch.Tensor, chunk_size: int) -> torch.Tensor:
        batch_size, seq_len, dim = x.shape
        x = x.view(batch_size, seq_len // chunk_size, chunk_size, dim)
        return x.mean(dim=2)

    def _reduce_sequence_by_learned(
        self, x: torch.Tensor, chunk_size: int, aggregator: nn.Linear
    ) -> torch.Tensor:
        batch_size, seq_len, dim = x.shape
        x = x.view(batch_size, seq_len // chunk_size, chunk_size * dim)
        return aggregator(x)

    def forward(
        self,
        masked_emg: torch.Tensor,
        masked_actions: torch.Tensor,
        task_idx: torch.Tensor,
        mask_positions_emg: torch.Tensor,
        return_output: bool = False,
        emg_window: torch.Tensor | None = None,
        action_window: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        _ = (emg_window, action_window)
        if masked_emg.dim() != 3 or masked_emg.shape[1] != self.window_size or masked_emg.shape[2] != self.channels:
            raise ValueError(
                f"Expected masked_emg shape (B, {self.window_size}, {self.channels}), got {tuple(masked_emg.shape)}"
            )
        batch_size = masked_emg.size(0)

        emg_proj = self.emg_embedding(masked_emg.transpose(1, 2))
        if self.use_input_layernorm:
            emg_proj = self.emg_in_layer_norm(emg_proj.transpose(1, 2)).transpose(1, 2)

        if self.mask_alignment != "aligned":
            raise ValueError(f"Unsupported mask_alignment: {self.mask_alignment!r}")

        mask_tokens = self.linear_projection_learnable_mask.expand(batch_size, -1, self.window_size)
        mask_pos_t = mask_positions_emg.transpose(1, 2)[:, 0, :].unsqueeze(1).expand(-1, self.embedding_dim, -1)
        mask_pos_f = mask_pos_t.type_as(mask_tokens)
        emg_proj = emg_proj * (1.0 - mask_pos_f) + mask_tokens * mask_pos_f

        emg_tokens = (
            emg_proj.transpose(1, 2)
            + self.emg_modality_specific_embedding["emg_id_embedding"]
            + self.emg_positional_encoding
        )
        action_tokens = (
            self.action_embedding(masked_actions)
            + self.action_modality_specific_embedding
            + self.action_positional_encoding
        )

        src = torch.cat([emg_tokens, action_tokens], dim=1)
        seq_len = src.size(1)

        task3_rows = (task_idx == 3).nonzero(as_tuple=False).flatten()
        if task3_rows.numel() > 0:
            attention_mask = torch.zeros((batch_size, seq_len, seq_len), dtype=torch.bool, device=src.device)
            attention_mask[task3_rows, : self.window_size, self.window_size :] = True
            attention_mask[task3_rows, self.window_size :, : self.window_size] = True
            attention_mask = attention_mask.repeat_interleave(self.nhead, dim=0)
            encoded = self.transformer_encoder(src, mask=attention_mask)
        else:
            encoded = self.transformer_encoder(src)
        if return_output:
            return encoded

        emg_encoded = encoded[:, : self.window_size, :]
        action_encoded = encoded[:, self.window_size :, :]

        emg_output = self.emg_output_projection(emg_encoded.transpose(1, 2)).transpose(1, 2)

        if self.output_reduction_method == "none":
            action_output = self.action_output_projection(action_encoded)
        elif self.output_reduction_method == "pooling":
            action_output = self.action_output_projection(self._reduce_sequence_by_pooling(action_encoded, self.chunk_size))
        else:
            action_output = self.action_output_projection(
                self._reduce_sequence_by_learned(action_encoded, self.chunk_size, self.chunk_aggregator)
            )

        return emg_output, action_output

    def predict_action_logits(self, emg_window: torch.Tensor) -> torch.Tensor:
        """Query all intent tokens with ``<MASK>`` and return ``(B, W, num_classes)`` logits."""
        batch_size = emg_window.size(0)
        mask_actions = torch.full(
            (batch_size, self.window_size),
            self.num_classes,
            dtype=torch.long,
            device=emg_window.device,
        )
        task_idx = torch.zeros(batch_size, dtype=torch.long, device=emg_window.device)
        mask_pos_emg = torch.zeros_like(emg_window, dtype=torch.bool)
        _, action_out = self.forward(emg_window, mask_actions, task_idx, mask_pos_emg)
        return action_out[:, :, : self.num_classes]


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(np.sum(exp, axis=axis, keepdims=True), 1e-12)


@dataclass
class LookaheadLogitAggregator:
    """Streaming smoothed look-ahead aggregator implementing ReactEMG Section III-C."""

    window_size: int = 600
    lookahead: int = 50
    step_size: int = 20
    maj_vote_range: str = "future"
    likelihood_format: str = "probs"
    weight_max_factor: float = 1.5
    weighting_method: str = "equal"
    num_classes: int = 6

    _current_step: int = field(default=0, init=False, repr=False)
    _last_decision_step: int = field(default=-10_000_000, init=False, repr=False)
    _last_pred: int = field(default=0, init=False, repr=False)
    _last_probs: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32), init=False, repr=False)
    _timestep_logits: dict[int, list[np.ndarray]] = field(default_factory=dict, init=False, repr=False)
    _history: deque[int] = field(default_factory=lambda: deque(maxlen=2048), init=False, repr=False)

    def __post_init__(self) -> None:
        self.lookahead = max(0, min(int(self.lookahead), self.window_size - 1))
        self.step_size = max(1, int(self.step_size))
        self.reset()

    def reset(self) -> None:
        self._current_step = 0
        self._last_decision_step = -10_000_000
        self._last_pred = 0
        self._last_probs = np.full(self.num_classes, 1.0 / max(1, self.num_classes), dtype=np.float32)
        self._timestep_logits.clear()
        self._history.clear()

    def push_window_logits(self, logits_wc: np.ndarray, step_increment: int = 20) -> tuple[int, np.ndarray]:
        """Push ``(W, num_classes)`` logits from window ending at current streaming step."""
        arr = np.asarray(logits_wc, dtype=np.float32)
        if arr.shape != (self.window_size, self.num_classes):
            raise ValueError(f"Expected logits shape ({self.window_size}, {self.num_classes}), got {arr.shape}")

        end_t = self._current_step
        start_t = end_t - self.window_size + 1
        horizon_start = max(start_t, end_t - self.lookahead - self.step_size)
        for tau in range(horizon_start, end_t + 1):
            local_idx = tau - start_t
            self._timestep_logits.setdefault(tau, []).append(arr[local_idx])

        target_tau = max(start_t, end_t - self.lookahead)
        should_update = (end_t - self._last_decision_step) >= self.step_size or self._last_decision_step < 0

        if should_update and target_tau in self._timestep_logits:
            candidates = self._timestep_logits[target_tau]
            if self.maj_vote_range == "single":
                candidates = [candidates[-1]]
            stacked = np.stack(candidates, axis=0).astype(np.float64)

            values = _softmax(stacked, axis=-1) if self.likelihood_format == "probs" else stacked
            n = values.shape[0]
            if self.weighting_method in ("weighted", "linear") and n > 1:
                ramp = np.linspace(1.0, float(self.weight_max_factor), n, dtype=np.float64)
                weights = (ramp / np.sum(ramp))[:, np.newaxis]
            else:
                weights = np.full((n, 1), 1.0 / n, dtype=np.float64)

            agg = np.sum(values * weights, axis=0)
            if self.likelihood_format == "logits":
                probs = _softmax(agg, axis=-1).astype(np.float32)
            else:
                probs = (agg / max(float(np.sum(agg)), 1e-12)).astype(np.float32)

            self._last_pred = int(np.argmax(probs))
            self._last_probs = probs
            self._last_decision_step = end_t
            self._history.append(self._last_pred)

        prune_before = target_tau - self.step_size
        for stale in [k for k in self._timestep_logits if k < prune_before]:
            del self._timestep_logits[stale]

        self._current_step += max(1, int(step_increment))
        return self._last_pred, self._last_probs.copy()


class ReactEMGClassifier(BaseEMGModel):
    """6-class ReactEMG classifier wrapped as a drop-in :class:`BaseEMGModel`."""

    handles_normalization: bool = True
    is_reactemg: bool = True

    def __init__(
        self,
        channels: int = 8,
        targets: int = 15,
        window_size: int | None = 600,
        num_classes: int = 6,
        embedding_dim: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
        activation: str = "gelu",
        embedding_method: str = "linear_projection",
        mask_alignment: str = "aligned",
        share_pe: bool = True,
        tie_weight: bool = False,
        use_input_layernorm: bool = True,
        lookahead: int = 50,
        step_size: int = 20,
        maj_vote_range: str = "future",
        likelihood_format: str = "probs",
        weight_max_factor: float = 1.5,
        weighting_method: str = "equal",
        transition_alpha: float = 0.35,
        median_filter_size: int = 3,
        medfilt_order: str = "before_rec",
        scale_divisor: float = 128.0,
        hand_choice: str = "right",
        params: Mapping[str, Any] | None = None,
        **_legacy_kwargs: object,
    ) -> None:
        resolved_window = int(window_size) if window_size is not None else 600
        super().__init__(channels=channels, targets=targets, window_size=resolved_window)

        self.length = 1
        self.num_classes = int(num_classes)
        self.class_names: tuple[str, ...] = tuple(CLASS_NAMES_6[: self.num_classes])
        self.median_filter_size = int(median_filter_size)
        self.medfilt_order = str(medfilt_order)
        self.scale_divisor = float(scale_divisor)
        self.hand_choice = str(hand_choice)
        self.params = dict(params) if params is not None else None

        self.backbone = Any2Any_Model(
            embedding_dim=int(embedding_dim),
            nhead=int(nhead),
            dropout=float(dropout),
            activation=str(activation),
            num_layers=int(num_layers),
            window_size=self.window_size,
            embedding_method=str(embedding_method),
            mask_alignment=str(mask_alignment),
            share_pe=bool(share_pe),
            tie_weight=bool(tie_weight),
            use_input_layernorm=bool(use_input_layernorm),
            num_classes=self.num_classes,
            channels=self.channels,
        )

        pose_bank = np.stack([intent_to_angles(i, params=self.params) for i in range(self.num_classes)], axis=0)
        self.register_buffer("_canonical_angles_deg", torch.from_numpy(pose_bank.astype(np.float32)))

        self.aggregator = LookaheadLogitAggregator(
            window_size=self.window_size,
            lookahead=int(lookahead),
            step_size=int(step_size),
            maj_vote_range=str(maj_vote_range),
            likelihood_format=str(likelihood_format),
            weight_max_factor=float(weight_max_factor),
            weighting_method=str(weighting_method),
            num_classes=self.num_classes,
        )
        self.pose_mapper = IntentPoseMapper(params=self.params, transition_alpha=transition_alpha)

        self.last_intent_id: int = 0
        self.last_intent_name: str = self.class_names[0]
        self.last_class_probs: np.ndarray = np.full(
            self.num_classes, 1.0 / max(1, self.num_classes), dtype=np.float32
        )

    def reset(self) -> None:
        self.aggregator.reset()
        self.pose_mapper.reset()
        self.last_intent_id = 0
        self.last_intent_name = self.class_names[0]
        self.last_class_probs = np.full(self.num_classes, 1.0 / max(1, self.num_classes), dtype=np.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map EMG batch ``(B, C, W)`` or ``(B, W, C)`` -> ``(B, 15)`` joint angles in ``[0, 180]``."""
        orig_device = x.device
        target_device = self.backbone.emg_embedding.weight.device
        x_dev = x.to(device=target_device, dtype=torch.float32)

        if x_dev.dim() != 3:
            raise ValueError(f"Expected 3D tensor, got shape {tuple(x_dev.shape)}")

        if x_dev.shape[2] == self.channels:
            emg_bwc = x_dev
        elif x_dev.shape[1] == self.channels:
            emg_bwc = x_dev.transpose(1, 2)
        else:
            raise ValueError(f"Cannot align tensor shape {tuple(x_dev.shape)} with channels={self.channels}")

        t_in = emg_bwc.shape[1]
        if t_in < self.window_size:
            pad_len = self.window_size - t_in
            pad = torch.zeros((emg_bwc.shape[0], pad_len, self.channels), device=target_device, dtype=emg_bwc.dtype)
            emg_bwc = torch.cat([pad, emg_bwc], dim=1)
        elif t_in > self.window_size:
            emg_bwc = emg_bwc[:, -self.window_size :, :]

        logits_bwc = self.backbone.predict_action_logits(emg_bwc)
        tail_len = min(self.aggregator.lookahead + 1, self.window_size)
        tail_probs = torch.softmax(logits_bwc[:, -tail_len:, :], dim=-1).mean(dim=1)  # (B, num_classes)
        angles = tail_probs @ self._canonical_angles_deg[:, : self.targets]
        return torch.clamp(angles, 0.0, 180.0).to(device=orig_device)

    @torch.no_grad()
    def predict_intent_step(
        self,
        raw_window: np.ndarray,
        step_increment: int | None = None,
    ) -> tuple[int, str, np.ndarray, np.ndarray, np.ndarray]:
        """Run one streaming ReactEMG inference + look-ahead smoothing + pose step.

        Args:
            raw_window: Un-bandpassed Myo sEMG window ``(C, W)`` or ``(W, C)``.
            step_increment: Number of new samples since previous step (defaults to ``step_size``).

        Returns:
            ``(intent_id, intent_name, class_probs, smoothed_angles_15, controls_20)``
        """
        self.eval()
        emg_tc = preprocess_reactemg_window(
            raw_window,
            median_filter_size=self.median_filter_size,
            medfilt_order=self.medfilt_order,
            scale_divisor=self.scale_divisor,
            hand_choice=self.hand_choice,
        )

        if emg_tc.shape[0] < self.window_size:
            pad = np.zeros((self.window_size - emg_tc.shape[0], self.channels), dtype=np.float32)
            emg_tc = np.concatenate([pad, emg_tc], axis=0)
        elif emg_tc.shape[0] > self.window_size:
            emg_tc = emg_tc[-self.window_size :, :]

        dev = self.backbone.emg_embedding.weight.device
        x_t = torch.from_numpy(emg_tc[np.newaxis, ...]).to(device=dev, dtype=torch.float32)
        logits_wc = self.backbone.predict_action_logits(x_t)[0].detach().cpu().numpy()

        inc = self.aggregator.step_size if step_increment is None else int(step_increment)
        intent_id, class_probs = self.aggregator.push_window_logits(logits_wc, step_increment=inc)
        intent_name = self.class_names[intent_id] if intent_id < len(self.class_names) else str(intent_id)
        angles_deg, controls = self.pose_mapper.step(intent_id)

        self.last_intent_id = intent_id
        self.last_intent_name = intent_name
        self.last_class_probs = class_probs
        return intent_id, intent_name, class_probs, angles_deg, controls

    @torch.no_grad()
    def predict_window(self, window: np.ndarray) -> np.ndarray:
        """Return 15-DOF hand angles for a single window ``(C, W)`` or ``(W, C)``."""
        _, _, _, angles_deg, _ = self.predict_intent_step(window)
        return angles_deg

    def load_pretrained_weights(
        self,
        checkpoint_path: str | Path,
        map_location: str | torch.device = "cpu",
        device: str | torch.device | None = None,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Load roamlab/reactemg, BRI-TrainingPipeline, or classifier checkpoint."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found at: {path}")

        loc = device if device is not None else map_location
        ckpt = torch.load(path, map_location=loc, weights_only=False)
        args_dict = dict(ckpt.get("args_dict", {})) if isinstance(ckpt, dict) else {}

        if args_dict:
            target_dev = self.backbone.emg_embedding.weight.device
            ckpt_win = int(args_dict.get("window_size", self.window_size))
            ckpt_dim = int(args_dict.get("embedding_dim", self.backbone.embedding_dim))
            ckpt_layers = int(args_dict.get("num_layers", self.backbone.num_layers))
            ckpt_heads = int(args_dict.get("nhead", self.backbone.nhead))
            ckpt_classes = int(args_dict.get("num_classes", self.num_classes))
            if (
                ckpt_win != self.window_size
                or ckpt_dim != self.backbone.embedding_dim
                or ckpt_layers != self.backbone.num_layers
                or ckpt_heads != self.backbone.nhead
                or ckpt_classes != self.num_classes
            ):
                self.window_size = ckpt_win
                self.num_classes = ckpt_classes
                self.backbone = Any2Any_Model(
                    embedding_dim=ckpt_dim,
                    nhead=ckpt_heads,
                    dropout=float(args_dict.get("dropout", 0.15)),
                    activation=str(args_dict.get("activation", "gelu")),
                    num_layers=ckpt_layers,
                    window_size=ckpt_win,
                    embedding_method=str(args_dict.get("embedding_method", "linear_projection")),
                    mask_alignment=str(args_dict.get("mask_alignment", "aligned")),
                    share_pe=bool(args_dict.get("share_pe", True)),
                    tie_weight=bool(args_dict.get("tie_weight", False)),
                    use_input_layernorm=bool(args_dict.get("use_input_layernorm", True)),
                    num_classes=ckpt_classes,
                    channels=int(args_dict.get("channels", self.channels)),
                ).to(target_dev)
                self.aggregator.window_size = ckpt_win
                self.aggregator.num_classes = ckpt_classes
                self.aggregator.reset()

        if isinstance(ckpt, dict) and "model_info" in ckpt and isinstance(ckpt["model_info"], dict):
            raw_state = ckpt["model_info"].get("model_state_dict", ckpt["model_info"])
        elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            raw_state = ckpt["model_state_dict"]
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            raw_state = ckpt["state_dict"]
        else:
            raw_state = ckpt

        if isinstance(raw_state, dict):
            cleaned = {
                str(k).removeprefix("module.").removeprefix("backbone."): v
                for k, v in raw_state.items()
            }
            # Allow loading directly into backbone (roamlab/reactemg format) or full wrapper
            self.backbone.load_state_dict(cleaned, strict=strict)

        return ckpt if isinstance(ckpt, dict) else {}
