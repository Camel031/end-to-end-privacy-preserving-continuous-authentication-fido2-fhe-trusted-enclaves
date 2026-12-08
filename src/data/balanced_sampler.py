"""Class-balanced batch sampler for SupCon-style training.

When training a SupCon (Khosla et al. 2020) or batch_all triplet model
on a dataset with many distinct classes, the standard random shuffle
produces batches where almost every anchor has zero (or one) positives
in-batch, which collapses the optimization. SupCon's anti-collapse
property requires multiple positives per anchor.

This module provides:

- `WindowKeystrokeDataset`: thin dataset wrapping `{user_id: [windows]}`,
  yielding `(window_tensor, integer_label)` per item.
- `BalancedBatchSampler`: yields batches of `K` users × `M` windows per
  user. Each batch has size `K * M`, with each user contributing `M`
  windows so every anchor in the batch has `M - 1` positives.
"""
from __future__ import annotations

import random
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src.data.feature_engineer import pad_or_truncate


class WindowKeystrokeDataset(Dataset):
    """One (window, integer_label) item per dataset position.

    `sessions[user_id]` is a list of window arrays (already feature-
    extracted and shaped (n_keystrokes, num_features)). The dataset
    builds a flat index of (user_id, window_idx_within_user) and a
    contiguous integer label per user.
    """

    def __init__(
        self,
        sessions: dict[str, list[np.ndarray]],
        sequence_length: int = 128,
        augment: bool = False,
        jitter_std: float = 0.0,
    ) -> None:
        self.sequence_length = sequence_length
        # Training-time augmentation for the SupCon/balanced path. Previously
        # the Trainer accepted augment/jitter_std but only wired them into the
        # TripletKeystrokeDataset branch, so every balanced_batch encoder (all
        # tablet modalities) trained with zero augmentation. Additive Gaussian
        # jitter on real (non-padding) positions is the IMU-appropriate default
        # (accel/gyro windows are all-continuous); only enabled when augment is
        # true AND jitter_std>0. Keystroke configs keep augment:false so an
        # integer key/ASCII column is never perturbed.
        self.augment = bool(augment)
        self.jitter_std = float(jitter_std)
        self.sessions = {
            uid: ws for uid, ws in sessions.items() if len(ws) >= 2
        }
        self.user_ids = sorted(self.sessions.keys())
        self.user_to_label = {uid: i for i, uid in enumerate(self.user_ids)}

        self._index: list[tuple[str, int]] = []
        for uid in self.user_ids:
            for w_idx in range(len(self.sessions[uid])):
                self._index.append((uid, w_idx))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        uid, w_idx = self._index[idx]
        window = pad_or_truncate(self.sessions[uid][w_idx], self.sequence_length)
        if self.augment and self.jitter_std > 0.0:
            window = self._jitter(window)
        return torch.from_numpy(window), self.user_to_label[uid]

    def _jitter(self, window: np.ndarray) -> np.ndarray:
        """Add Gaussian noise (std jitter_std) to real (non-padding) rows.

        Real rows are the non-all-zero positions; padding stays untouched so
        the downstream padding detector still classifies it as padding. Noise
        is applied across all feature channels, which is correct for the
        all-continuous IMU windows this augmentation is intended for.
        """
        is_real = window.any(axis=-1)
        if not is_real.any():
            return window
        out = window.copy()
        noise = (np.random.randn(*window.shape).astype(window.dtype)
                 * self.jitter_std)
        out[is_real] += noise[is_real]
        return out

    def windows_per_user(self) -> dict[str, list[int]]:
        """Return `user_id -> [dataset_indices that belong to this user]`."""
        out: dict[str, list[int]] = {uid: [] for uid in self.user_ids}
        for i, (uid, _) in enumerate(self._index):
            out[uid].append(i)
        return out


class BalancedBatchSampler(Sampler[list[int]]):
    """Yield batches of `num_users_per_batch * num_windows_per_user` indices.

    Each batch picks `K` distinct users without replacement (within the
    batch) and `M` windows from each, so the batch has shape
    `[K*M, ...]` with every user appearing exactly `M` times. SupCon /
    batch_all then see `M - 1` positives per anchor.

    Users with fewer than `M` total windows are excluded so the per-user
    `random.sample(..., M)` always succeeds.

    Parameters
    ----------
    dataset
        A `WindowKeystrokeDataset`.
    num_users_per_batch
        K. Must be >= 2 to give negatives in batch.
    num_windows_per_user
        M. Must be >= 2 to give positives per anchor.
    num_batches
        How many batches per epoch. If `None`, defaults to
        `len(dataset) // (K * M)` so each window has approximately one
        chance per epoch to appear.
    seed
        Optional RNG seed for the per-batch user/window draws.
    """

    def __init__(
        self,
        dataset: WindowKeystrokeDataset,
        num_users_per_batch: int = 8,
        num_windows_per_user: int = 8,
        num_batches: int | None = None,
        seed: int | None = None,
    ) -> None:
        if num_users_per_batch < 2:
            raise ValueError("num_users_per_batch must be >= 2")
        if num_windows_per_user < 2:
            raise ValueError("num_windows_per_user must be >= 2")

        self.K = num_users_per_batch
        self.M = num_windows_per_user

        per_user = dataset.windows_per_user()
        eligible_users = [u for u, idxs in per_user.items() if len(idxs) >= self.M]
        if len(eligible_users) < self.K:
            raise ValueError(
                f"need at least {self.K} users with >= {self.M} windows each, "
                f"got {len(eligible_users)}"
            )

        self.user_pool = eligible_users
        self.user_indices = {u: per_user[u] for u in eligible_users}

        if num_batches is None:
            num_batches = max(1, len(dataset) // (self.K * self.M))
        self.num_batches = num_batches
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(self.num_batches):
            users = self.rng.sample(self.user_pool, self.K)
            batch: list[int] = []
            for u in users:
                batch.extend(self.rng.sample(self.user_indices[u], self.M))
            yield batch
