"""WaveFormer 6-class sEMG classifier and streaming inference wrapper for BRI-InferencePipeline."""

from __future__ import annotations

import json
import math
from functools import partial
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.kinematics.intent_mapping import CLASS_NAMES_6, IntentPoseMapper, intent_to_angles
from src.model.base import BaseEMGModel
from src.preprocess import preprocess_waveformer_window

try:
    import pywt as _pywt
except ImportError:  # pragma: no cover - optional dependency; pure-PyTorch db1 included
    _pywt = None


def trunc_normal_(
    tensor: torch.Tensor, mean: float = 0.0, std: float = 1.0, a: float = -2.0, b: float = 2.0
) -> torch.Tensor:
    with torch.no_grad():
        return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=mean + a * std, b=mean + b * std)


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000.0**omega)
    pos_flat = pos.reshape(-1)
    out = np.einsum("m,d->md", pos_flat, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_1d_sincos_pos_embed(embed_dim: int, grid_size: int, cls_token: bool = False) -> np.ndarray:
    grid_w = np.arange(grid_size, dtype=np.float32)
    pos_embed = get_1d_sincos_pos_embed_from_grid(embed_dim, grid_w)
    if cls_token:
        pos_embed = np.concatenate([np.zeros((1, embed_dim), dtype=np.float32), pos_embed], axis=0)
    return pos_embed


def _wavelet_coefficients(wave: str) -> tuple[list[float], list[float], list[float], list[float]]:
    if _pywt is not None:
        w = _pywt.Wavelet(wave)
        return list(w.dec_lo), list(w.dec_hi), list(w.rec_lo), list(w.rec_hi)

    name = str(wave).lower()
    if name in ("db1", "haar"):
        s = 2.0**-0.5
        return [s, s], [-s, s], [s, s], [s, -s]
    if name == "db2":
        sq3 = math.sqrt(3.0)
        denom = 4.0 * math.sqrt(2.0)
        rec_lo = [(1.0 + sq3) / denom, (3.0 + sq3) / denom, (3.0 - sq3) / denom, (1.0 - sq3) / denom]
        rec_hi = [rec_lo[3], -rec_lo[2], rec_lo[1], -rec_lo[0]]
        return rec_lo[::-1], rec_hi[::-1], rec_lo, rec_hi
    raise ValueError(f"Unsupported wavelet {wave!r} without PyWavelets installed; use 'db1' or 'db2'.")


class PatchEmbed(nn.Module):
    def __init__(
        self,
        input_channels: int = 1,
        patch_size: tuple[int, int] = (1, 20),
        embed_dim: int = 256,
        norm_layer: type[nn.Module] | None = nn.LayerNorm,
        activation_fct: type[nn.Module] | None = nn.GELU,
        flatten: bool = False,
    ) -> None:
        super().__init__()
        self.patch_size = (int(patch_size[0]), int(patch_size[1]))
        self.embed_dim = int(embed_dim)
        self.flatten = bool(flatten)
        self.proj = nn.Conv2d(input_channels, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm = norm_layer(self.embed_dim) if norm_layer is not None else nn.Identity()
        self.act_ft = activation_fct() if activation_fct is not None else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.act_ft(x)
        x = x.permute(0, 3, 1, 2)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)
        return x


def create_learnable_wavelet_filter(
    wave: str,
    in_size: int,
    out_size: int,
    init_scale: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[nn.Parameter, nn.Parameter]:
    dec_lo_l, dec_hi_l, rec_lo_l, rec_hi_l = _wavelet_coefficients(wave)

    dec_hi = torch.tensor(dec_hi_l[::-1], dtype=dtype)
    dec_lo = torch.tensor(dec_lo_l[::-1], dtype=dtype)
    dec_filters_2d = torch.stack(
        [
            dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
            dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
            dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
            dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1),
        ],
        dim=0,
    )
    dec_filters_2d = dec_filters_2d[:, None].repeat(in_size, 1, 1, 1) * float(init_scale)

    rec_hi = torch.tensor(rec_hi_l[::-1], dtype=dtype).flip(dims=[0])
    rec_lo = torch.tensor(rec_lo_l[::-1], dtype=dtype).flip(dims=[0])
    rec_filters_2d = torch.stack(
        [
            rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1),
            rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1),
            rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1),
            rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1),
        ],
        dim=0,
    )
    rec_filters_2d = rec_filters_2d[:, None].repeat(out_size, 1, 1, 1) * float(init_scale)

    return nn.Parameter(dec_filters_2d, requires_grad=True), nn.Parameter(rec_filters_2d, requires_grad=True)


def wavelet_transform(x: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    _b, c, _h, _w = x.shape
    pad = (filters.shape[-1] // 2, filters.shape[-2] // 2)
    out = F.conv2d(x, filters, bias=None, stride=2, groups=c, padding=pad)
    b_out, _c_out, new_h, new_w = out.shape
    return out.view(b_out, c, 4, new_h, new_w)


def inverse_wavelet_transform(x: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    b, c, _four, hh, ww = x.shape
    out = x.reshape(b, c * 4, hh, ww)
    pad = (filters.shape[3] // 2, filters.shape[2] // 2)
    return F.conv_transpose2d(out, filters, stride=2, groups=c, padding=pad)


class _ScaleModule(nn.Module):
    def __init__(self, dims: list[int], init_scale: float = 1.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(*dims) * float(init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x


class WTConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        bias: bool = True,
        wt_levels: int = 3,
        wt_type: str = "db1",
        init_scale: float = 1.0,
        highfreq_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert in_channels == out_channels
        self.in_channels = int(in_channels)
        self.wt_levels = int(wt_levels)
        self.stride = int(stride)
        self.highfreq_dropout = float(highfreq_dropout)

        dec_filters, rec_filters = create_learnable_wavelet_filter(
            wave=wt_type,
            in_size=self.in_channels,
            out_size=self.in_channels,
            init_scale=init_scale,
        )
        self.wt_filter = dec_filters
        self.iwt_filter = rec_filters

        self.base_conv = nn.Conv2d(
            self.in_channels,
            self.in_channels,
            kernel_size=kernel_size,
            padding="same",
            stride=1,
            dilation=1,
            groups=self.in_channels,
            bias=bias,
        )
        self.base_scale = _ScaleModule([1, self.in_channels, 1, 1], init_scale=1.0)

        self.wavelet_convs = nn.ModuleList(
            [
                nn.Conv2d(
                    self.in_channels * 4,
                    self.in_channels * 4,
                    kernel_size=kernel_size,
                    padding="same",
                    stride=1,
                    dilation=1,
                    groups=self.in_channels * 4,
                    bias=False,
                )
                for _ in range(self.wt_levels)
            ]
        )
        self.wavelet_scale = nn.ModuleList(
            [_ScaleModule([1, self.in_channels * 4, 1, 1], init_scale=0.1) for _ in range(self.wt_levels)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_ll_in_levels: list[torch.Tensor] = []
        x_h_in_levels: list[torch.Tensor] = []
        shapes_in_levels: list[torch.Size] = []

        curr_x_ll = x
        for lvl in range(self.wt_levels):
            curr_shape = curr_x_ll.shape
            shapes_in_levels.append(curr_shape)

            if (curr_shape[2] % 2 != 0) or (curr_shape[3] % 2 != 0):
                pad_h = curr_shape[2] % 2
                pad_w = curr_shape[3] % 2
                curr_x_ll = F.pad(curr_x_ll, (0, pad_w, 0, pad_h))

            dec_out = wavelet_transform(curr_x_ll, self.wt_filter)
            out_reshape = dec_out.view(dec_out.shape[0], dec_out.shape[1] * 4, dec_out.shape[3], dec_out.shape[4])
            out_reshape = self.wavelet_convs[lvl](out_reshape)
            out_reshape = self.wavelet_scale[lvl](out_reshape)
            out_reshape = out_reshape.view(*dec_out.shape)

            lf = out_reshape[:, :, 0, :, :]
            hf = out_reshape[:, :, 1:4, :, :]
            if self.highfreq_dropout > 0.0 and self.training:
                hf = F.dropout(hf, p=self.highfreq_dropout, training=True)

            dec_mod = torch.cat([lf.unsqueeze(2), hf], dim=2)
            curr_x_ll = dec_mod[:, :, 0, :, :]
            x_ll_in_levels.append(curr_x_ll)
            x_h_in_levels.append(dec_mod[:, :, 1:4, :, :])

        next_x_ll: torch.Tensor | int = 0
        for lvl in reversed(range(self.wt_levels)):
            curr_x_ll = x_ll_in_levels[lvl] + next_x_ll
            curr_x_h = x_h_in_levels[lvl]
            curr_shape = shapes_in_levels[lvl]
            cat_4 = torch.cat([curr_x_ll.unsqueeze(2), curr_x_h], dim=2)
            recon = inverse_wavelet_transform(cat_4, self.iwt_filter)
            next_x_ll = recon[:, :, : curr_shape[2], : curr_shape[3]]

        x_tag = next_x_ll
        x_base = self.base_scale(self.base_conv(x))
        return x_base + x_tag


class DepthwiseSeparableConvWithWTConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        wt_levels: int = 3,
        wt_type: str = "db1",
        highfreq_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.depthwise = WTConv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            wt_levels=wt_levels,
            wt_type=wt_type,
            highfreq_dropout=highfreq_dropout,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0:
            random_tensor.div_(keep_prob)
        return x * random_tensor


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act(self.fc1(x)))
        x = self.drop2(self.fc2(x))
        return x


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        assert dim % 2 == 0
        self.dim = int(dim)
        self.base = float(base)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim))
        self.register_buffer("_inv_freq", inv_freq, persistent=False)
        self._cached_seq_len: int = 0
        self._cached_cos: torch.Tensor | None = None
        self._cached_sin: torch.Tensor | None = None

    def _get_cos_sin(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._cached_cos is None
            or self._cached_sin is None
            or self._cached_seq_len < seq_len
            or self._cached_cos.device != device
            or self._cached_cos.dtype != dtype
        ):
            pos = torch.arange(seq_len, dtype=torch.float32, device=device)
            freqs = pos[:, None] * self._inv_freq.to(device=device)[None, :]
            self._cached_cos = torch.cos(freqs).to(dtype).unsqueeze(1).unsqueeze(1)
            self._cached_sin = torch.sin(freqs).to(dtype).unsqueeze(1).unsqueeze(1)
            self._cached_seq_len = seq_len
        return self._cached_cos[:seq_len], self._cached_sin[:seq_len]

    def forward(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        b, h, n, d = x.shape
        cos_val, sin_val = self._get_cos_sin(seq_len, x.device, x.dtype)

        x_reshape = x.permute(2, 0, 1, 3).reshape(n, b, h, d // 2, 2)
        x_even, x_odd = x_reshape[..., 0], x_reshape[..., 1]
        x_even_out = x_even * cos_val - x_odd * sin_val
        x_odd_out = x_even * sin_val + x_odd * cos_val
        x_out = torch.stack([x_even_out, x_odd_out], dim=-1).reshape(n, b, h, d)
        return x_out.permute(1, 2, 0, 3)


class RoPEAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        rope_dim: int | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = int(num_heads)
        self.dim = int(dim)
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(self.dim, self.dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.rope_dim = self.head_dim if rope_dim is None else int(rope_dim)
        assert self.rope_dim % 2 == 0
        self.rope_q = RotaryEmbedding(self.rope_dim)
        self.rope_k = RotaryEmbedding(self.rope_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if 0 < self.rope_dim <= self.head_dim:
            q_rope, q_rem = q[..., : self.rope_dim], q[..., self.rope_dim :]
            k_rope, k_rem = k[..., : self.rope_dim], k[..., self.rope_dim :]
            q = torch.cat([self.rope_q(q_rope, seq_len=n), q_rem], dim=-1)
            k = torch.cat([self.rope_k(k_rope, seq_len=n), k_rem], dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            attn = attn + mask
        attn = self.attn_drop(torch.softmax(attn, dim=-1))
        x_out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(x_out))


class WaveFormerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 2.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = RoPEAttention(dim=dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * float(mlp_ratio)), act_layer=nn.GELU, drop=drop)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x), attn_mask))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class WaveFormer(nn.Module):
    """WaveFormer 6-class sEMG gesture recognition backbone."""

    def __init__(
        self,
        channels: int = 8,
        num_classes: int = 6,
        window_size: int = 200,
        time_steps: int | None = None,
        patch_size: tuple[int, int] = (1, 20),
        input_channels: int = 1,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        wt_levels: int = 3,
        wt_type: str = "db1",
        wt_kernel_size: int = 3,
        highfreq_dropout: float = 0.1,
        dropout: float = 0.1,
        drop_path: float = 0.1,
        norm_layer: type[nn.Module] | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__()
        _ = kwargs
        self.channels = int(channels)
        self.num_classes = int(num_classes)
        self.window_size = int(time_steps if time_steps is not None else window_size)
        self.input_channels = int(input_channels)
        self.patch_size = (int(patch_size[0]), int(patch_size[1]))
        self.embed_dim = int(embed_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.wt_levels = int(wt_levels)
        self.wt_type = str(wt_type)
        self.wt_kernel_size = int(wt_kernel_size)
        self.highfreq_dropout = float(highfreq_dropout)
        self.dropout = float(dropout)
        self.drop_path = float(drop_path)

        if norm_layer is None:
            norm_layer = partial(nn.LayerNorm, eps=1e-6)

        self.patch_embed = PatchEmbed(
            input_channels=self.input_channels,
            patch_size=self.patch_size,
            embed_dim=self.embed_dim,
            flatten=False,
        )
        self.wavelet_conv = DepthwiseSeparableConvWithWTConv2d(
            in_channels=self.embed_dim,
            out_channels=self.embed_dim,
            kernel_size=self.wt_kernel_size,
            wt_levels=self.wt_levels,
            wt_type=self.wt_type,
            highfreq_dropout=self.highfreq_dropout,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.grid_height = max(1, self.channels // self.patch_size[0])
        self.max_num_patches_x = max(1, self.window_size // self.patch_size[1])
        self.pos_embed_x = nn.Parameter(
            torch.zeros(1, self.max_num_patches_x + 1, self.embed_dim // 2), requires_grad=False
        )
        self.pos_embed_y = nn.Embedding(self.grid_height + 1, self.embed_dim // 2, padding_idx=0)

        dpr = np.linspace(0.0, self.drop_path, self.depth).tolist() if self.depth > 0 else []
        self.blocks = nn.ModuleList(
            [
                WaveFormerBlock(
                    dim=self.embed_dim,
                    num_heads=self.num_heads,
                    mlp_ratio=self.mlp_ratio,
                    qkv_bias=True,
                    drop=self.dropout,
                    attn_drop=0.0,
                    drop_path=float(dpr[i]),
                    norm_layer=norm_layer,
                )
                for i in range(self.depth)
            ]
        )
        self.norm = norm_layer(self.embed_dim)
        self.fc_norm = nn.LayerNorm(self.embed_dim, eps=1e-6)
        self.head = nn.Linear(self.embed_dim, self.num_classes)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        _pos_y = torch.randn(self.pos_embed_y.num_embeddings - 1, self.pos_embed_y.embedding_dim) * 0.02
        trunc_normal_(_pos_y, std=0.02)
        with torch.no_grad():
            self.pos_embed_y.weight[1:] = _pos_y
        _pos_x = get_1d_sincos_pos_embed(self.pos_embed_x.shape[-1], self.pos_embed_x.shape[-2] - 1, cls_token=True)
        self.pos_embed_x.data.copy_(torch.from_numpy(_pos_x).float().unsqueeze(0))
        w = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)
        trunc_normal_(self.head.weight, std=0.01)
        if self.head.bias is not None:
            nn.init.constant_(self.head.bias, 0.0)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0.0)
            nn.init.constant_(m.weight, 1.0)

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            return x
        if x.dim() == 3:
            if x.shape[1] == self.channels:
                return x.unsqueeze(1)
            if x.shape[2] == self.channels:
                return x.transpose(1, 2).unsqueeze(1)
        raise ValueError(
            f"Expected shape (B, 1, {self.channels}, T), (B, {self.channels}, T), or (B, T, {self.channels}); "
            f"got {tuple(x.shape)}"
        )

    def forward_features(self, x: torch.Tensor, pos_embed_y: torch.Tensor | None = None) -> torch.Tensor:
        x_4d = self._prepare_input(x)
        x = self.patch_embed(x_4d)
        x = self.wavelet_conv(x)

        bsz, dim, hp, wp = x.shape
        if pos_embed_y is None:
            y_ids = torch.arange(1, hp + 1, device=x.device, dtype=torch.long)
            pos_y = self.pos_embed_y(y_ids.clamp(max=self.grid_height))
            pos_y = pos_y.unsqueeze(1).expand(hp, wp, -1).unsqueeze(0).expand(bsz, -1, -1, -1)
        else:
            pos_y = self.pos_embed_y(pos_embed_y.clamp(max=self.grid_height))

        if wp <= self.max_num_patches_x:
            pos_x_seq = self.pos_embed_x[:, 1 : 1 + wp, :]
        else:
            pos_x_seq = F.interpolate(
                self.pos_embed_x[:, 1:, :].transpose(1, 2), size=wp, mode="linear", align_corners=False
            ).transpose(1, 2)
        pos_x = pos_x_seq.unsqueeze(1).expand(bsz, hp, wp, -1)
        pos_2d = torch.cat([pos_y, pos_x], dim=-1).reshape(bsz, hp * wp, dim).to(dtype=x.dtype)

        x_tokens = x.flatten(2).transpose(1, 2) + pos_2d
        cls_token = self.cls_token.expand(bsz, -1, -1)
        x_seq = torch.cat((cls_token, x_tokens), dim=1)
        for blk in self.blocks:
            x_seq = blk(x_seq)
        return self.norm(x_seq)[:, 0]

    def forward_with_embedding(
        self, x: torch.Tensor, pos_embed_y: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.fc_norm(self.forward_features(x, pos_embed_y=pos_embed_y))
        return self.head(emb), emb

    def forward(self, x: torch.Tensor, pos_embed_y: torch.Tensor | None = None) -> torch.Tensor:
        emb = self.forward_features(x, pos_embed_y=pos_embed_y)
        return self.head(self.fc_norm(emb))


EPN612_CANONICAL_RMS: np.ndarray = np.array(
    [
        [1.7, 1.9, 2.6, 1.8, 1.5, 1.3, 1.3, 1.5],         # 0: Relax
        [17.2, 15.8, 30.3, 31.8, 16.4, 9.5, 14.2, 16.7],  # 1: Open
        [28.3, 28.6, 23.8, 28.2, 20.6, 11.7, 17.8, 26.8], # 2: Close
        [26.1, 16.0, 18.5, 14.7, 10.5, 17.6, 30.1, 26.7], # 3: Wave-In
        [10.0, 17.6, 36.7, 40.4, 23.4, 12.6, 9.6, 8.0],   # 4: Wave-Out
        [11.3, 9.9, 18.5, 23.8, 18.2, 10.4, 16.3, 19.3],  # 5: Pinch
    ],
    dtype=np.float32,
)


def Waveformer_base(**kwargs: object) -> WaveFormer:
    defaults: dict[str, object] = {
        "embed_dim": 256,
        "depth": 6,
        "num_heads": 8,
        "mlp_ratio": 2.0,
        "wt_levels": 3,
        "wt_type": "db1",
        "wt_kernel_size": 3,
        "highfreq_dropout": 0.1,
    }
    defaults.update(kwargs)
    return WaveFormer(**defaults)  # type: ignore[arg-type]


class WaveFormerClassifier(BaseEMGModel):
    """Streaming WaveFormer 6-class classifier implementing the BaseEMGModel contract."""

    def __init__(
        self,
        channels: int = 8,
        targets: int = 15,
        window_size: int = 200,
        num_classes: int = 6,
        patch_size: tuple[int, int] | list[int] = (1, 20),
        input_channels: int = 1,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        wt_levels: int = 3,
        wt_type: str = "db1",
        wt_kernel_size: int = 3,
        highfreq_dropout: float = 0.1,
        dropout: float = 0.1,
        drop_path: float = 0.1,
        prob_ema_alpha: float = 0.55,
        transition_alpha: float = 0.35,
        scale_divisor: float = 128.0,
        hand_choice: str = "right",
        remove_dc: bool = True,
        params: Mapping[str, Any] | None = None,
        **_unused: object,
    ) -> None:
        super().__init__(channels=channels, targets=targets, window_size=window_size)
        self.num_classes = int(num_classes)
        self.handles_normalization = True
        self.is_waveformer = True
        self.is_intent_classifier = True  # Enables worker's raw-buffer intent-step execution path
        self.scale_divisor = float(scale_divisor)
        self.hand_choice = str(hand_choice)
        self.remove_dc = bool(remove_dc)
        self.prob_ema_alpha = float(prob_ema_alpha)

        ps = (int(patch_size[0]), int(patch_size[1]))
        self.backbone = WaveFormer(
            channels=self.channels,
            num_classes=self.num_classes,
            window_size=self.window_size,
            patch_size=ps,
            input_channels=int(input_channels),
            embed_dim=int(embed_dim),
            depth=int(depth),
            num_heads=int(num_heads),
            mlp_ratio=float(mlp_ratio),
            wt_levels=int(wt_levels),
            wt_type=str(wt_type),
            wt_kernel_size=int(wt_kernel_size),
            highfreq_dropout=float(highfreq_dropout),
            dropout=float(dropout),
            drop_path=float(drop_path),
        )

        self.pose_mapper = IntentPoseMapper(params=params, transition_alpha=transition_alpha)
        self.class_names = tuple(CLASS_NAMES_6[: self.num_classes])

        canonical_list = [intent_to_angles(i, params=params) for i in range(self.num_classes)]
        self.register_buffer(
            "_canonical_angles_deg",
            torch.from_numpy(np.stack(canonical_list, axis=0)).to(dtype=torch.float32),
        )

        self.last_intent_id: int = 0
        self.last_intent_name: str = self.class_names[0]
        self.last_class_probs: np.ndarray = np.full(self.num_classes, 1.0 / max(1, self.num_classes), dtype=np.float32)
        self._ema_probs: np.ndarray | None = None

        self._cuda_graph: torch.cuda.CUDAGraph | None = None
        self._graph_static_in: torch.Tensor | None = None
        self._graph_static_out: torch.Tensor | None = None
        self._graph_static_emb: torch.Tensor | None = None
        self._graph_device: torch.device | None = None

        self.is_user_calibrated: bool = False
        self.calib_channel_perm: np.ndarray = np.arange(self.channels, dtype=np.int64)
        self.calib_rest_rms: np.ndarray = np.full(self.channels, 2.0, dtype=np.float32)
        self.calib_active_excursion: np.ndarray = np.full(self.channels, 25.0, dtype=np.float32)
        self.calib_prototypes: np.ndarray | None = None
        self.calib_epn_prior_prototypes: np.ndarray | None = None
        self.calib_class_bias: np.ndarray = np.zeros(self.num_classes, dtype=np.float32)
        self.calib_rest_mean_thresh: float = 0.17
        self.calib_rest_max_thresh: float = 0.42

    def _invalidate_cuda_graph(self) -> None:
        self._cuda_graph = None
        self._graph_static_in = None
        self._graph_static_out = None
        self._graph_static_emb = None
        self._graph_device = None

    def _apply(self, fn: Any) -> WaveFormerClassifier:
        self._invalidate_cuda_graph()
        return super()._apply(fn)

    def _forward_backbone_with_emb_fast(self, x_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            x_t.is_cuda
            and not self.training
            and not torch.is_grad_enabled()
            and tuple(x_t.shape) == (1, 1, self.channels, self.window_size)
        ):
            if self._cuda_graph is None or self._graph_device != x_t.device:
                try:
                    with torch.no_grad():
                        static_in = torch.zeros_like(x_t)
                        s = torch.cuda.Stream(device=x_t.device)
                        s.wait_stream(torch.cuda.current_stream(device=x_t.device))
                        with torch.cuda.stream(s):
                            for _ in range(3):
                                _ = self.backbone.forward_with_embedding(static_in)
                        torch.cuda.current_stream(device=x_t.device).wait_stream(s)
                        torch.cuda.synchronize(device=x_t.device)

                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=s):
                            static_out, static_emb = self.backbone.forward_with_embedding(static_in)
                        self._cuda_graph = g
                        self._graph_static_in = static_in
                        self._graph_static_out = static_out
                        self._graph_static_emb = static_emb
                        self._graph_device = x_t.device
                except Exception:
                    self._invalidate_cuda_graph()
                    return self.backbone.forward_with_embedding(x_t)
            assert (
                self._graph_static_in is not None
                and self._graph_static_out is not None
                and self._graph_static_emb is not None
                and self._cuda_graph is not None
            )
            self._graph_static_in.copy_(x_t)
            self._cuda_graph.replay()
            return self._graph_static_out.clone(), self._graph_static_emb.clone()
        return self.backbone.forward_with_embedding(x_t)

    def _forward_backbone_fast(self, x_t: torch.Tensor) -> torch.Tensor:
        return self._forward_backbone_with_emb_fast(x_t)[0]

    def _align_raw_window_cw(self, raw_window: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw_window, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D raw EMG window, got shape {arr.shape}")
        if arr.shape[0] == self.channels:
            w_cw = arr.copy()
        elif arr.shape[1] == self.channels:
            w_cw = arr.T.copy()
        else:
            raise ValueError(f"Neither axis matches channels={self.channels}: got {arr.shape}")
        t_in = w_cw.shape[1]
        if t_in < self.window_size:
            pad = np.zeros((self.channels, self.window_size - t_in), dtype=np.float32)
            w_cw = np.concatenate([pad, w_cw], axis=1)
        elif t_in > self.window_size:
            w_cw = w_cw[:, -self.window_size :]
        if self.remove_dc:
            w_cw = w_cw - np.mean(w_cw, axis=1, keepdims=True)
        return w_cw.astype(np.float32, copy=False)

    @torch.no_grad()
    def extract_multimodal_feature(
        self,
        raw_window: np.ndarray,
        channel_perm: np.ndarray | None = None,
        rest_rms: np.ndarray | None = None,
        active_excursion: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute L2-normalized spatial-wavelet feature vector ``(288,)`` for user-adapted matching."""
        self.eval()
        perm = self.calib_channel_perm if channel_perm is None else np.asarray(channel_perm, dtype=np.int64)
        b_c = self.calib_rest_rms if rest_rms is None else np.asarray(rest_rms, dtype=np.float32)
        a_c = (
            self.calib_active_excursion
            if active_excursion is None
            else np.asarray(active_excursion, dtype=np.float32)
        )

        w_cw = self._align_raw_window_cw(raw_window)
        c_rms = np.sqrt(np.mean(w_cw * w_cw, axis=1)).astype(np.float32)
        w_rot_cw = w_cw[perm, :]

        emg_rot = preprocess_waveformer_window(
            w_rot_cw,
            scale_divisor=self.scale_divisor,
            hand_choice=self.hand_choice,
            remove_dc=self.remove_dc,
        )
        dev = self.backbone.patch_embed.proj.weight.device
        x_t = torch.from_numpy(emg_rot[np.newaxis, np.newaxis, ...]).to(device=dev, dtype=torch.float32)
        logits_t, emb_t = self._forward_backbone_with_emb_fast(x_t)
        logits_np = logits_t[0].detach().cpu().numpy().astype(np.float32)
        emb_np = emb_t[0].detach().cpu().numpy().astype(np.float32)

        e_norm = emb_np / (float(np.linalg.norm(emb_np)) + 1e-8)
        u_raw = np.clip((c_rms - b_c) / np.maximum(a_c, 1.0), 0.0, 2.0)
        u_rot = u_raw[perm].astype(np.float32)
        u_dist = u_rot / (float(np.sum(u_rot)) + 1e-6)
        c_rot = c_rms[perm].astype(np.float32)
        l_norm = np.log1p(c_rot) / 4.0
        n_norm = c_rot / (float(np.sum(c_rot)) + 1e-6)

        vec = np.concatenate(
            [e_norm * 1.0, u_rot * 0.9, u_dist * 1.8, l_norm * 0.8, n_norm * 1.8],
            axis=0,
        ).astype(np.float32)
        vec = vec / (float(np.linalg.norm(vec)) + 1e-8)
        return vec, u_rot, logits_np

    def reset(self) -> None:
        self.pose_mapper.reset()
        self.last_intent_id = 0
        self.last_intent_name = self.class_names[0]
        self.last_class_probs = np.full(self.num_classes, 1.0 / max(1, self.num_classes), dtype=np.float32)
        self._ema_probs = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map EMG batch ``(B, C, W)`` or ``(B, W, C)`` -> ``(B, 15)`` joint angles in ``[0, 180]``."""
        orig_device = x.device
        target_device = self.backbone.patch_embed.proj.weight.device
        x_dev = x.to(device=target_device, dtype=torch.float32)

        if x_dev.dim() == 4:
            x_in = x_dev
        elif x_dev.dim() == 3:
            if x_dev.shape[1] == self.channels:
                emg_bct = x_dev
            elif x_dev.shape[2] == self.channels:
                emg_bct = x_dev.transpose(1, 2)
            else:
                raise ValueError(f"Cannot align tensor shape {tuple(x_dev.shape)} with channels={self.channels}")

            t_in = emg_bct.shape[-1]
            if t_in < self.window_size:
                pad = torch.zeros((emg_bct.shape[0], self.channels, self.window_size - t_in), device=target_device)
                emg_bct = torch.cat([pad, emg_bct], dim=-1)
            elif t_in > self.window_size:
                emg_bct = emg_bct[:, :, -self.window_size :]
            x_in = emg_bct.unsqueeze(1)
        else:
            raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(x_dev.shape)}")

        if (
            not self.training
            and not torch.is_grad_enabled()
            and tuple(x_in.shape) == (1, 1, self.channels, self.window_size)
        ):
            logits = self._forward_backbone_fast(x_in)
        else:
            logits = self.backbone(x_in)
        probs = torch.softmax(logits, dim=-1)
        angles = probs @ self._canonical_angles_deg[:, : self.targets]
        return torch.clamp(angles, 0.0, 180.0).to(device=orig_device)

    @torch.no_grad()
    def predict_intent_step(
        self,
        raw_window: np.ndarray,
        step_increment: int | None = None,
        window_end_index: int | None = None,
    ) -> tuple[int, str, np.ndarray, np.ndarray, np.ndarray]:
        """Classify a single raw Myo window ``(C, W)`` or ``(W, C)`` in <2 ms and map to 15-DOF/20-DOF."""
        _ = (step_increment, window_end_index)
        self.eval()
        dev = self.backbone.patch_embed.proj.weight.device

        if self.is_user_calibrated and self.calib_prototypes is not None:
            vec, u_rot, _ = self.extract_multimodal_feature(raw_window)
            sims = (self.calib_prototypes @ vec) + self.calib_class_bias[: self.calib_prototypes.shape[0]]
            is_rest = (
                float(np.mean(u_rot)) < self.calib_rest_mean_thresh
                and float(np.max(u_rot)) < self.calib_rest_max_thresh
            )
            if is_rest:
                logits = np.full(self.num_classes, -2.0, dtype=np.float32)
                logits[0] = 6.0
            else:
                logits = (sims * 16.0).astype(np.float32)
        else:
            emg_cw = preprocess_waveformer_window(
                raw_window,
                scale_divisor=self.scale_divisor,
                hand_choice=self.hand_choice,
                remove_dc=self.remove_dc,
            )
            if emg_cw.shape[1] < self.window_size:
                pad = np.zeros((self.channels, self.window_size - emg_cw.shape[1]), dtype=np.float32)
                emg_cw = np.concatenate([pad, emg_cw], axis=1)
            elif emg_cw.shape[1] > self.window_size:
                emg_cw = emg_cw[:, -self.window_size :]

            x_t = torch.from_numpy(emg_cw[np.newaxis, np.newaxis, ...]).to(device=dev, dtype=torch.float32)
            logits = self._forward_backbone_fast(x_t)[0].detach().cpu().numpy()

        shifted = logits - np.max(logits)
        exp_l = np.exp(shifted)
        raw_probs = (exp_l / np.maximum(np.sum(exp_l), 1e-12)).astype(np.float32)

        if self._ema_probs is None or self.prob_ema_alpha >= 1.0:
            smoothed_probs = raw_probs
        else:
            a = self.prob_ema_alpha
            smoothed_probs = (a * raw_probs + (1.0 - a) * self._ema_probs).astype(np.float32)
            smoothed_probs = smoothed_probs / max(float(np.sum(smoothed_probs)), 1e-12)

        self._ema_probs = smoothed_probs
        intent_id = int(np.argmax(smoothed_probs))
        intent_name = self.class_names[intent_id] if intent_id < len(self.class_names) else str(intent_id)
        angles_deg, controls = self.pose_mapper.step(intent_id)

        self.last_intent_id = intent_id
        self.last_intent_name = intent_name
        self.last_class_probs = smoothed_probs
        return intent_id, intent_name, smoothed_probs, angles_deg, controls

    @torch.no_grad()
    def predict_window(self, window: np.ndarray) -> np.ndarray:
        _, _, _, angles_deg, _ = self.predict_intent_step(window)
        return angles_deg

    def load_pretrained_weights(
        self,
        checkpoint_path: str | Path,
        map_location: str | torch.device = "cpu",
        device: str | torch.device | None = None,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Load WaveFormer checkpoint trained by BRI-TrainingPipeline."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found at: {path}")

        loc = device if device is not None else map_location
        ckpt = torch.load(path, map_location=loc, weights_only=False)
        args_dict = dict(ckpt.get("args_dict", {})) if isinstance(ckpt, dict) else {}

        if args_dict:
            target_dev = self.backbone.patch_embed.proj.weight.device
            patch_raw = args_dict.get("patch_size", list(self.backbone.patch_size))
            ckpt_ps = (int(patch_raw[0]), int(patch_raw[1]))
            ckpt_win = int(args_dict.get("window_size", self.window_size))
            ckpt_dim = int(args_dict.get("embed_dim", self.backbone.embed_dim))
            ckpt_depth = int(args_dict.get("depth", self.backbone.depth))
            ckpt_heads = int(args_dict.get("num_heads", self.backbone.num_heads))
            ckpt_mlp = float(args_dict.get("mlp_ratio", self.backbone.mlp_ratio))
            ckpt_lvl = int(args_dict.get("wt_levels", self.backbone.wt_levels))
            ckpt_classes = int(args_dict.get("num_classes", self.num_classes))
            if (
                ckpt_win != self.window_size
                or ckpt_ps != self.backbone.patch_size
                or ckpt_dim != self.backbone.embed_dim
                or ckpt_depth != self.backbone.depth
                or ckpt_heads != self.backbone.num_heads
                or ckpt_mlp != self.backbone.mlp_ratio
                or ckpt_lvl != self.backbone.wt_levels
                or ckpt_classes != self.num_classes
            ):
                self.window_size = ckpt_win
                self.num_classes = ckpt_classes
                self.backbone = WaveFormer(
                    channels=int(args_dict.get("channels", self.channels)),
                    num_classes=ckpt_classes,
                    window_size=ckpt_win,
                    patch_size=ckpt_ps,
                    input_channels=int(args_dict.get("input_channels", self.backbone.input_channels)),
                    embed_dim=ckpt_dim,
                    depth=ckpt_depth,
                    num_heads=ckpt_heads,
                    mlp_ratio=ckpt_mlp,
                    wt_levels=ckpt_lvl,
                    wt_type=str(args_dict.get("wt_type", self.backbone.wt_type)),
                    wt_kernel_size=int(args_dict.get("wt_kernel_size", self.backbone.wt_kernel_size)),
                    highfreq_dropout=float(args_dict.get("highfreq_dropout", self.backbone.highfreq_dropout)),
                    dropout=float(args_dict.get("dropout", self.backbone.dropout)),
                    drop_path=float(args_dict.get("drop_path", self.backbone.drop_path)),
                ).to(target_dev)
                self.reset()

            if "scale_divisor" in args_dict:
                self.scale_divisor = float(args_dict["scale_divisor"])
            if "hand_choice" in args_dict:
                self.hand_choice = str(args_dict["hand_choice"])
            if "remove_dc" in args_dict:
                self.remove_dc = bool(args_dict["remove_dc"])

        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            raw_state = ckpt["model_state_dict"]
        elif isinstance(ckpt, dict) and "model_info" in ckpt and isinstance(ckpt["model_info"], dict):
            raw_state = ckpt["model_info"].get("model_state_dict", ckpt["model_info"])
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            raw_state = ckpt["state_dict"]
        else:
            raw_state = ckpt

        if isinstance(raw_state, dict):
            cleaned = {str(k).removeprefix("module.").removeprefix("backbone."): v for k, v in raw_state.items()}
            self.backbone.load_state_dict(cleaned, strict=strict)
        self._invalidate_cuda_graph()

        return ckpt if isinstance(ckpt, dict) else {}

    def _slice_class_windows(self, raw_data: Sequence[np.ndarray] | np.ndarray) -> list[np.ndarray]:
        if isinstance(raw_data, (list, tuple)):
            chunks_cw: list[np.ndarray] = []
            for item in raw_data:
                arr = np.asarray(item, dtype=np.float32)
                if arr.ndim != 2:
                    continue
                if arr.shape[0] == self.channels:
                    chunks_cw.append(arr)
                elif arr.shape[1] == self.channels:
                    chunks_cw.append(arr.T)
            if not chunks_cw:
                return []
            seq_cw = np.concatenate(chunks_cw, axis=1)
        else:
            arr = np.asarray(raw_data, dtype=np.float32)
            if arr.ndim != 2:
                return []
            if arr.shape[0] == self.channels:
                seq_cw = arr
            elif arr.shape[1] == self.channels:
                seq_cw = arr.T
            else:
                raise ValueError(f"Neither axis matches channels={self.channels}: got shape {arr.shape}")

        if seq_cw.shape[1] >= max(300, self.window_size + 60):
            seq_cw = seq_cw[:, 60:]

        t_len = seq_cw.shape[1]
        if t_len == 0:
            return []
        if t_len < self.window_size:
            reps = (self.window_size // t_len) + 1
            w = np.tile(seq_cw, (1, reps))[:, : self.window_size].astype(np.float32)
            if self.remove_dc:
                w = w - np.mean(w, axis=1, keepdims=True)
            return [w]

        windows: list[np.ndarray] = []
        for s in range(0, t_len - self.window_size + 1, 20):
            w = seq_cw[:, s : s + self.window_size].astype(np.float32)
            if self.remove_dc:
                w = w - np.mean(w, axis=1, keepdims=True)
            windows.append(w)
        return windows

    def _synthesize_epn_prior_prototype(
        self,
        class_id: int,
        perm: np.ndarray,
        rest_rms: np.ndarray,
        active_excursion: np.ndarray,
    ) -> np.ndarray:
        c_idx = int(class_id) % len(EPN612_CANONICAL_RMS)
        c_e = EPN612_CANONICAL_RMS[c_idx][: self.channels]
        inv_perm = np.argsort(perm)
        u_e = np.clip((c_e - 1.6) / 28.0, 0.0, 2.0)
        c_user_sim = rest_rms + u_e[inv_perm] * active_excursion

        t_ax = np.arange(self.window_size, dtype=np.float32) / 200.0
        rng = np.random.default_rng(2025 + c_idx)
        feats: list[np.ndarray] = []
        for _ in range(6):
            w = np.zeros((self.channels, self.window_size), dtype=np.float32)
            for ch in range(self.channels):
                freqs = rng.uniform(22.0, 82.0, size=6)
                phases = rng.uniform(0.0, 2.0 * np.pi, size=6)
                sig = np.mean(np.sin(2.0 * np.pi * freqs[:, None] * t_ax[None, :] + phases[:, None]), axis=0)
                sig = sig - float(np.mean(sig))
                sig = sig / max(float(np.sqrt(np.mean(sig * sig))), 1e-6)
                w[ch] = sig * c_user_sim[ch]
            vec, _, _ = self.extract_multimodal_feature(
                w,
                channel_perm=perm,
                rest_rms=rest_rms,
                active_excursion=active_excursion,
            )
            feats.append(vec)
        proto = np.mean(np.stack(feats, axis=0), axis=0).astype(np.float32)
        proto /= float(np.linalg.norm(proto)) + 1e-8
        return proto

    def fit_user_calibration(
        self,
        class_segments: Mapping[int, Sequence[np.ndarray] | np.ndarray],
        epn_prior_prototypes: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Adapt pod rotation, per-pod baseline/gain, and 6-class prototypes to the live wearer."""
        if epn_prior_prototypes is not None:
            self.calib_epn_prior_prototypes = np.asarray(epn_prior_prototypes, dtype=np.float32).copy()

        class_windows: dict[int, list[np.ndarray]] = {}
        class_med_rms: dict[int, np.ndarray] = {}
        for c_id in range(self.num_classes):
            seg = class_segments.get(c_id)
            if seg is None:
                continue
            wins = self._slice_class_windows(seg)
            if not wins:
                continue
            class_windows[c_id] = wins
            rms_mat = np.stack([np.sqrt(np.mean(w * w, axis=1)) for w in wins], axis=0)
            class_med_rms[c_id] = np.median(rms_mat, axis=0).astype(np.float32)

        if not class_windows:
            raise ValueError("Calibration received no valid EMG windows across any gesture class.")

        if 0 in class_med_rms:
            b_c = np.maximum(class_med_rms[0], 1.0).astype(np.float32)
        else:
            all_meds = np.stack(list(class_med_rms.values()), axis=0)
            b_c = np.maximum(np.min(all_meds, axis=0) * 0.6, 2.0).astype(np.float32)

        active_ids = [c for c in class_med_rms if c > 0]
        if active_ids:
            active_med_mat = np.stack([class_med_rms[c] for c in active_ids], axis=0)
            max_med = np.max(active_med_mat, axis=0)
            a_c = np.maximum(max_med - b_c, 5.0).astype(np.float32)
        else:
            a_c = np.full(self.channels, 25.0, dtype=np.float32)

        ext_vecs = [
            np.clip((class_med_rms[c] - b_c) / a_c, 0.0, 2.0) for c in (1, 4) if c in class_med_rms
        ]
        flx_vecs = [
            np.clip((class_med_rms[c] - b_c) / a_c, 0.0, 2.0) for c in (2, 3) if c in class_med_rms
        ]
        u_ext = np.mean(np.stack(ext_vecs, axis=0), axis=0) if ext_vecs else None
        u_flx = np.mean(np.stack(flx_vecs, axis=0), axis=0) if flx_vecs else None

        epn_ext_dir = (EPN612_CANONICAL_RMS[1][: self.channels] - EPN612_CANONICAL_RMS[0][: self.channels]).astype(
            np.float32
        )
        epn_flx_dir = (
            0.5 * (EPN612_CANONICAL_RMS[2][: self.channels] + EPN612_CANONICAL_RMS[3][: self.channels])
            - EPN612_CANONICAL_RMS[0][: self.channels]
        ).astype(np.float32)

        best_shift = 0
        best_score = -1e9
        base_idx = np.arange(self.channels, dtype=np.int64)
        for sh in range(self.channels):
            cand_perm = np.roll(base_idx, sh)
            score = 0.0
            if u_ext is not None:
                v_e = u_ext[cand_perm]
                v_e = v_e / (float(np.linalg.norm(v_e)) + 1e-8)
                e_dir = epn_ext_dir / (float(np.linalg.norm(epn_ext_dir)) + 1e-8)
                score += float(np.dot(v_e, e_dir))
            if u_flx is not None:
                v_f = u_flx[cand_perm]
                v_f = v_f / (float(np.linalg.norm(v_f)) + 1e-8)
                f_dir = epn_flx_dir / (float(np.linalg.norm(epn_flx_dir)) + 1e-8)
                score += float(np.dot(v_f, f_dir))
            if score > best_score:
                best_score = score
                best_shift = sh

        perm = np.roll(base_idx, best_shift).astype(np.int64)
        sample_vec, _, _ = self.extract_multimodal_feature(
            next(iter(class_windows.values()))[0],
            channel_perm=perm,
            rest_rms=b_c,
            active_excursion=a_c,
        )
        feat_dim = int(sample_vec.shape[0])
        p_mat = np.zeros((self.num_classes, feat_dim), dtype=np.float32)
        bias = np.zeros(self.num_classes, dtype=np.float32)

        for c_id in range(self.num_classes):
            if c_id in class_windows:
                vecs = [
                    self.extract_multimodal_feature(w, channel_perm=perm, rest_rms=b_c, active_excursion=a_c)[0]
                    for w in class_windows[c_id]
                ]
                proto = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
                bias[c_id] = 0.0
            elif self.calib_epn_prior_prototypes is not None and c_id < len(self.calib_epn_prior_prototypes):
                proto = self.calib_epn_prior_prototypes[c_id].astype(np.float32).copy()
                bias[c_id] = -0.025 if c_id > 0 else 0.0
            elif self.calib_prototypes is not None and c_id < len(self.calib_prototypes):
                proto = self.calib_prototypes[c_id].astype(np.float32).copy()
                bias[c_id] = -0.025 if c_id > 0 else 0.0
            else:
                proto = self._synthesize_epn_prior_prototype(c_id, perm=perm, rest_rms=b_c, active_excursion=a_c)
                bias[c_id] = -0.025 if c_id > 0 else 0.0
            proto /= float(np.linalg.norm(proto)) + 1e-8
            p_mat[c_id] = proto

        self.calib_channel_perm = perm
        self.calib_rest_rms = b_c
        self.calib_active_excursion = a_c
        self.calib_prototypes = p_mat
        self.calib_class_bias = bias
        self.is_user_calibrated = True
        self.reset()

        ext_pod = int(np.argmax(u_ext)) if u_ext is not None else 0
        flex_pod = int(np.argmax(u_flx)) if u_flx is not None else 0
        return {
            "extensor_pod": ext_pod + 1,
            "flexor_pod": flex_pod + 1,
            "channel_perm": perm.tolist(),
            "calibrated_classes": sorted(class_windows.keys()),
        }

    def clear_calibration(self) -> None:
        self.is_user_calibrated = False
        self.calib_channel_perm = np.arange(self.channels, dtype=np.int64)
        self.calib_rest_rms = np.full(self.channels, 2.0, dtype=np.float32)
        self.calib_active_excursion = np.full(self.channels, 25.0, dtype=np.float32)
        self.calib_prototypes = None
        self.calib_class_bias = np.zeros(self.num_classes, dtype=np.float32)
        self.reset()

    def save_calibration(self, path: str | Path) -> Path:
        if not self.is_user_calibrated or self.calib_prototypes is None:
            raise ValueError("Cannot save calibration before user calibration has been fitted.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": 1,
            "channels": int(self.channels),
            "num_classes": int(self.num_classes),
            "window_size": int(self.window_size),
            "channel_perm": self.calib_channel_perm.astype(int).tolist(),
            "rest_rms": self.calib_rest_rms.astype(float).tolist(),
            "active_excursion": self.calib_active_excursion.astype(float).tolist(),
            "prototypes": self.calib_prototypes.astype(float).tolist(),
            "epn_prior_prototypes": (
                self.calib_epn_prior_prototypes.astype(float).tolist()
                if self.calib_epn_prior_prototypes is not None
                else None
            ),
            "class_bias": self.calib_class_bias.astype(float).tolist(),
            "rest_mean_thresh": float(self.calib_rest_mean_thresh),
            "rest_max_thresh": float(self.calib_rest_max_thresh),
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return out_path

    def load_calibration(self, path: str | Path) -> bool:
        in_path = Path(path)
        if not in_path.is_file():
            return False
        with open(in_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            return False
        if int(payload.get("channels", self.channels)) != self.channels:
            return False
        if int(payload.get("num_classes", self.num_classes)) != self.num_classes:
            return False
        protos = np.asarray(payload.get("prototypes", []), dtype=np.float32)
        if protos.ndim != 2 or protos.shape[0] != self.num_classes:
            return False
        perm = np.asarray(payload.get("channel_perm", list(range(self.channels))), dtype=np.int64)
        rest_rms = np.asarray(payload.get("rest_rms", [2.0] * self.channels), dtype=np.float32)
        active_exc = np.asarray(payload.get("active_excursion", [25.0] * self.channels), dtype=np.float32)
        bias = np.asarray(payload.get("class_bias", [0.0] * self.num_classes), dtype=np.float32)
        if perm.shape != (self.channels,) or rest_rms.shape != (self.channels,) or active_exc.shape != (self.channels,):
            return False

        protos = protos / (np.linalg.norm(protos, axis=1, keepdims=True) + 1e-8)
        prior_raw = payload.get("epn_prior_prototypes")
        if prior_raw is not None:
            prior_arr = np.asarray(prior_raw, dtype=np.float32)
            if prior_arr.shape == protos.shape:
                self.calib_epn_prior_prototypes = prior_arr
        self.calib_channel_perm = perm
        self.calib_rest_rms = rest_rms
        self.calib_active_excursion = np.maximum(active_exc, 1.0)
        self.calib_prototypes = protos
        self.calib_class_bias = (
            bias[: self.num_classes]
            if bias.shape[0] >= self.num_classes
            else np.zeros(self.num_classes, dtype=np.float32)
        )
        self.calib_rest_mean_thresh = float(payload.get("rest_mean_thresh", self.calib_rest_mean_thresh))
        self.calib_rest_max_thresh = float(payload.get("rest_max_thresh", self.calib_rest_max_thresh))
        self.is_user_calibrated = True
        self.reset()
        return True
