"""Torch-free calibration, RMS feature extraction, and intent-decoding mixin for WaveFormer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.kinematics.intent_mapping import IntentPoseMapper
from src.preprocess import preprocess_waveformer_window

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


class WaveFormerCalibrationMixin:
    """Shared NumPy calibration, Rest short-circuiting, and intent decoding logic.

    Subclasses must define:
        ``channels``, ``targets``, ``window_size``, ``num_classes``, ``embed_dim``,
        ``scale_divisor``, ``hand_choice``, ``remove_dc``, ``prob_ema_alpha``,
        ``pose_mapper``, ``class_names``, and ``_run_backbone_batch(x_bct)``.
    """

    channels: int
    targets: int
    window_size: int
    num_classes: int
    embed_dim: int
    scale_divisor: float
    hand_choice: str
    remove_dc: bool
    prob_ema_alpha: float
    pose_mapper: IntentPoseMapper
    class_names: tuple[str, ...]

    def _init_intent_calibration_state(self) -> None:
        self.handles_normalization = True
        self.is_waveformer = True
        self.is_intent_classifier = True

        self.last_intent_id: int = 0
        self.last_intent_name: str = self.class_names[0]
        self.last_class_probs: np.ndarray = np.full(
            self.num_classes, 1.0 / max(1, self.num_classes), dtype=np.float32
        )
        self._ema_probs: np.ndarray | None = None
        self._backbone_calls: int = 0
        self._rest_short_circuits: int = 0

        self.is_user_calibrated: bool = False
        self.calib_channel_perm: np.ndarray = np.arange(self.channels, dtype=np.int64)
        self.calib_rest_rms: np.ndarray = np.full(self.channels, 2.0, dtype=np.float32)
        self.calib_active_excursion: np.ndarray = np.full(self.channels, 25.0, dtype=np.float32)
        self.calib_prototypes: np.ndarray | None = None
        self.calib_epn_prior_prototypes: np.ndarray | None = None
        self.calib_class_bias: np.ndarray = np.zeros(self.num_classes, dtype=np.float32)
        self.calib_rest_mean_thresh: float = 0.17
        self.calib_rest_max_thresh: float = 0.42

    def _run_backbone_batch(self, x_nchw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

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

    def _compute_rms_features(
        self,
        raw_window: np.ndarray,
        channel_perm: np.ndarray | None = None,
        rest_rms: np.ndarray | None = None,
        active_excursion: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        perm = self.calib_channel_perm if channel_perm is None else np.asarray(channel_perm, dtype=np.int64)
        b_c = self.calib_rest_rms if rest_rms is None else np.asarray(rest_rms, dtype=np.float32)
        a_c = (
            self.calib_active_excursion
            if active_excursion is None
            else np.asarray(active_excursion, dtype=np.float32)
        )
        w_cw = self._align_raw_window_cw(raw_window)
        c_rms = np.sqrt(np.mean(w_cw * w_cw, axis=1)).astype(np.float32)
        u_raw = np.clip((c_rms - b_c) / np.maximum(a_c, 1.0), 0.0, 2.0)
        u_rot = u_raw[perm].astype(np.float32)
        return w_cw, c_rms, u_rot, perm, b_c, a_c

    def _assemble_multimodal_vec(
        self,
        emb_np: np.ndarray,
        c_rms: np.ndarray,
        u_rot: np.ndarray,
        perm: np.ndarray,
    ) -> np.ndarray:
        e_norm = emb_np / (float(np.linalg.norm(emb_np)) + 1e-8)
        u_dist = u_rot / (float(np.sum(u_rot)) + 1e-6)
        c_rot = c_rms[perm].astype(np.float32)
        l_norm = np.log1p(c_rot) / 4.0
        n_norm = c_rot / (float(np.sum(c_rot)) + 1e-6)
        vec = np.concatenate(
            [e_norm * 1.0, u_rot * 0.9, u_dist * 1.8, l_norm * 0.8, n_norm * 1.8],
            axis=0,
        ).astype(np.float32)
        return vec / (float(np.linalg.norm(vec)) + 1e-8)

    def extract_multimodal_feature(
        self,
        raw_window: np.ndarray,
        channel_perm: np.ndarray | None = None,
        rest_rms: np.ndarray | None = None,
        active_excursion: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute L2-normalized spatial-wavelet feature vector ``(embed_dim + 4*channels,)``."""
        w_cw, c_rms, u_rot, perm, _b_c, _a_c = self._compute_rms_features(
            raw_window, channel_perm=channel_perm, rest_rms=rest_rms, active_excursion=active_excursion
        )
        emg_rot = preprocess_waveformer_window(
            w_cw[perm, :],
            scale_divisor=self.scale_divisor,
            hand_choice=self.hand_choice,
            remove_dc=self.remove_dc,
        )
        logits_b, emb_b = self._run_backbone_batch(emg_rot[np.newaxis, np.newaxis, ...])
        self._backbone_calls += 1
        vec = self._assemble_multimodal_vec(emb_b[0], c_rms, u_rot, perm)
        return vec, u_rot, logits_b[0]

    def extract_multimodal_features_batch(
        self,
        raw_windows: Sequence[np.ndarray],
        channel_perm: np.ndarray | None = None,
        rest_rms: np.ndarray | None = None,
        active_excursion: np.ndarray | None = None,
        batch_size: int = 16,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batched extraction of L2-normalized multimodal features for fast calibration."""
        if not raw_windows:
            feat_dim = int(self.embed_dim + 4 * self.channels)
            return (
                np.empty((0, feat_dim), dtype=np.float32),
                np.empty((0, self.channels), dtype=np.float32),
                np.empty((0, self.num_classes), dtype=np.float32),
            )

        rms_meta = [
            self._compute_rms_features(
                w, channel_perm=channel_perm, rest_rms=rest_rms, active_excursion=active_excursion
            )
            for w in raw_windows
        ]
        emg_batch = np.stack(
            [
                preprocess_waveformer_window(
                    w_cw[perm, :],
                    scale_divisor=self.scale_divisor,
                    hand_choice=self.hand_choice,
                    remove_dc=self.remove_dc,
                )
                for (w_cw, _c_rms, _u_rot, perm, _b_c, _a_c) in rms_meta
            ],
            axis=0,
        )[:, np.newaxis, ...].astype(np.float32, copy=False)

        bs = max(1, int(batch_size))
        logits_parts: list[np.ndarray] = []
        emb_parts: list[np.ndarray] = []
        for start in range(0, len(raw_windows), bs):
            chunk_nchw = emg_batch[start : start + bs]
            lb, eb = self._run_backbone_batch(chunk_nchw)
            self._backbone_calls += int(chunk_nchw.shape[0])
            logits_parts.append(lb)
            emb_parts.append(eb)

        logits_all = np.concatenate(logits_parts, axis=0)
        emb_all = np.concatenate(emb_parts, axis=0)
        vecs = np.stack(
            [
                self._assemble_multimodal_vec(emb_all[i], rms_meta[i][1], rms_meta[i][2], rms_meta[i][3])
                for i in range(len(raw_windows))
            ],
            axis=0,
        )
        u_rots = np.stack([m[2] for m in rms_meta], axis=0)
        return vecs, u_rots, logits_all

    def reset(self) -> None:
        self.pose_mapper.reset()
        self.last_intent_id = 0
        self.last_intent_name = self.class_names[0]
        self.last_class_probs = np.full(
            self.num_classes, 1.0 / max(1, self.num_classes), dtype=np.float32
        )
        self._ema_probs = None
        self._backbone_calls = 0
        self._rest_short_circuits = 0

    def predict_intent_step(
        self,
        raw_window: np.ndarray,
        step_increment: int | None = None,
        window_end_index: int | None = None,
    ) -> tuple[int, str, np.ndarray, np.ndarray, np.ndarray]:
        """Classify a single raw Myo window ``(C, W)`` or ``(W, C)`` and map to 15-DOF/20-DOF."""
        _ = (step_increment, window_end_index)

        if self.is_user_calibrated and self.calib_prototypes is not None:
            w_cw, c_rms, u_rot, perm, _b_c, _a_c = self._compute_rms_features(raw_window)
            is_rest = (
                float(np.mean(u_rot)) < self.calib_rest_mean_thresh
                and float(np.max(u_rot)) < self.calib_rest_max_thresh
            )
            if is_rest:
                self._rest_short_circuits += 1
                logits = np.full(self.num_classes, -2.0, dtype=np.float32)
                logits[0] = 6.0
            else:
                emg_rot = preprocess_waveformer_window(
                    w_cw[perm, :],
                    scale_divisor=self.scale_divisor,
                    hand_choice=self.hand_choice,
                    remove_dc=self.remove_dc,
                )
                _logits_b, emb_b = self._run_backbone_batch(emg_rot[np.newaxis, np.newaxis, ...])
                self._backbone_calls += 1
                vec = self._assemble_multimodal_vec(emb_b[0], c_rms, u_rot, perm)
                sims = (self.calib_prototypes @ vec) + self.calib_class_bias[: self.calib_prototypes.shape[0]]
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

            logits_b, _emb_b = self._run_backbone_batch(emg_cw[np.newaxis, np.newaxis, ...])
            self._backbone_calls += 1
            logits = logits_b[0]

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

    def predict_window(self, window: np.ndarray) -> np.ndarray:
        _, _, _, angles_deg, _ = self.predict_intent_step(window)
        return angles_deg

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
        sim_wins: list[np.ndarray] = []
        for _ in range(6):
            w = np.zeros((self.channels, self.window_size), dtype=np.float32)
            for ch in range(self.channels):
                freqs = rng.uniform(22.0, 82.0, size=6)
                phases = rng.uniform(0.0, 2.0 * np.pi, size=6)
                sig = np.mean(np.sin(2.0 * np.pi * freqs[:, None] * t_ax[None, :] + phases[:, None]), axis=0)
                sig = sig - float(np.mean(sig))
                sig = sig / max(float(np.sqrt(np.mean(sig * sig))), 1e-6)
                w[ch] = sig * c_user_sim[ch]
            sim_wins.append(w)
        vecs, _u, _l = self.extract_multimodal_features_batch(
            sim_wins,
            channel_perm=perm,
            rest_rms=rest_rms,
            active_excursion=active_excursion,
        )
        proto = np.mean(vecs, axis=0).astype(np.float32)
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
        feat_dim = int(self.embed_dim + 4 * self.channels)
        p_mat = np.zeros((self.num_classes, feat_dim), dtype=np.float32)
        bias = np.zeros(self.num_classes, dtype=np.float32)

        for c_id in range(self.num_classes):
            if c_id in class_windows:
                vecs, _u_rots, _logits = self.extract_multimodal_features_batch(
                    class_windows[c_id],
                    channel_perm=perm,
                    rest_rms=b_c,
                    active_excursion=a_c,
                )
                proto = np.mean(vecs, axis=0).astype(np.float32)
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
        expected_feat_dim = int(self.embed_dim + 4 * self.channels)
        protos = np.asarray(payload.get("prototypes", []), dtype=np.float32)
        if protos.ndim != 2 or protos.shape[0] != self.num_classes or protos.shape[1] != expected_feat_dim:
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
