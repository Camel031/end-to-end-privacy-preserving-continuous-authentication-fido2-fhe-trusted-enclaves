import random

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.feature_engineer import pad_or_truncate


class TripletKeystrokeDataset(Dataset):
    """Dataset that yields (anchor, positive, negative) triplets for Triplet Loss.

    Anchor and Positive come from the same user (different sessions).
    Negative comes from a different user.

    Optional timing-jitter augmentation: Gaussian noise on the four
    timing features (hold, inter-key, press, release latency) for real
    keystroke positions only. ASCII feature is never perturbed because
    the padding detector relies on it being non-zero for real events.
    """

    TIMING_FEATURE_INDICES = (0, 1, 2, 3)  # hold, inter, press, release latency
    ASCII_FEATURE_INDEX = 4

    def __init__(
        self,
        sessions: dict[str, list[np.ndarray]],
        sequence_length: int = 50,
        augment: bool = False,
        jitter_std: float = 0.02,
        feature_dropout_p: float = 0.0,
        time_stretch_std: float = 0.0,
    ) -> None:
        self.sequence_length = sequence_length
        self.sessions = {
            uid: sects for uid, sects in sessions.items() if len(sects) >= 2
        }
        self.user_ids = sorted(self.sessions.keys())
        self.augment = augment
        self.jitter_std = jitter_std
        self.feature_dropout_p = feature_dropout_p
        self.time_stretch_std = time_stretch_std

        # Build flat index: [(user_id, session_idx), ...]
        self._index: list[tuple[str, int]] = []
        for user_id in self.user_ids:
            for sess_idx in range(len(self.sessions[user_id])):
                self._index.append((user_id, sess_idx))

    def _maybe_augment(self, sequence: np.ndarray) -> np.ndarray:
        """Apply augmentations on real positions only, preserve padding.

        - Gaussian timing jitter (std `jitter_std`) on the four timing
          features when `jitter_std > 0`.
        - Per-keystroke timing dropout when `feature_dropout_p > 0`: at
          each real keystroke, with that probability, zero all four
          timing features (ASCII is preserved so the padding detector
          still classifies the position as real).
        - Whole-session time stretch when `time_stretch_std > 0`: scale
          all timing features by a single factor drawn from
          N(1.0, time_stretch_std) per call, simulating per-session
          typing speed variation. Clipped to [0, 1] after scaling.
        """
        if not self.augment:
            return sequence
        is_real = sequence.any(axis=-1)  # [seq_len]
        if not is_real.any():
            return sequence
        out = sequence.copy()

        # Compose augmentations on `out` so each step builds on the
        # previous one (jitter -> dropout -> time-stretch).
        if self.jitter_std > 0:
            noise = np.random.randn(*sequence.shape).astype(sequence.dtype) * self.jitter_std
            for fi in self.TIMING_FEATURE_INDICES:
                out[is_real, fi] += noise[is_real, fi]

        if self.feature_dropout_p > 0:
            drop_mask = (np.random.rand(sequence.shape[0]) < self.feature_dropout_p) & is_real
            if drop_mask.any():
                for fi in self.TIMING_FEATURE_INDICES:
                    out[drop_mask, fi] = 0.0

        if self.time_stretch_std > 0:
            scale = float(np.random.randn() * self.time_stretch_std + 1.0)
            for fi in self.TIMING_FEATURE_INDICES:
                out[is_real, fi] *= scale

        np.clip(out, 0.0, 1.0, out=out)
        return out

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str, str]:
        anchor_user, anchor_sess_idx = self._index[idx]

        # Positive: same user, different session
        pos_candidates = [
            i
            for i in range(len(self.sessions[anchor_user]))
            if i != anchor_sess_idx
        ]
        pos_sess_idx = random.choice(pos_candidates)

        # Negative: different user
        neg_user = random.choice(
            [u for u in self.user_ids if u != anchor_user]
        )
        neg_sess_idx = random.randrange(len(self.sessions[neg_user]))

        anchor = self._to_tensor(
            self._maybe_augment(self.sessions[anchor_user][anchor_sess_idx])
        )
        positive = self._to_tensor(
            self._maybe_augment(self.sessions[anchor_user][pos_sess_idx])
        )
        negative = self._to_tensor(
            self._maybe_augment(self.sessions[neg_user][neg_sess_idx])
        )

        return anchor, positive, negative, anchor_user, neg_user

    def _to_tensor(self, sequence: np.ndarray) -> torch.Tensor:
        padded = pad_or_truncate(sequence, self.sequence_length)
        return torch.from_numpy(padded)
