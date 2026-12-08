"""Paired (keystroke, mouse) dataset + balanced batch sampler.

Each dataset item is one paired (ks_window, ms_window) tuple coming
from the SAME session of one user. The pairing is positional: the
i-th keystroke window of session S is paired with the i-th mouse
window of session S (so sessions producing more keystroke windows
than mouse windows -- or vice versa -- only contribute min(K, M)
paired samples).

The integer label is the user id, so SupCon and batch-triplet losses
that read `labels` work unchanged.

The balanced batch sampler mirrors `BalancedBatchSampler` but draws
on this paired dataset's per-user index.
"""
from __future__ import annotations

import random
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src.data.feature_engineer import pad_or_truncate
from src.data.window_sampler import make_windows


def build_paired_index(
    ks_sessions: dict[str, list[np.ndarray]],
    ms_sessions: dict[str, list[np.ndarray]],
    ks_window: int,
    ms_window: int,
    ks_stride: int,
    ms_stride: int,
) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Slice every per-user session into paired ks/ms windows.

    For each session, window the keystroke array and mouse array
    independently and zip them position-wise. Returns
    ``user_id -> list[(ks_window, ms_window)]``.
    """
    out: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    common_users = ks_sessions.keys() & ms_sessions.keys()
    for uid in common_users:
        ks_list = ks_sessions[uid]
        ms_list = ms_sessions[uid]
        if len(ks_list) != len(ms_list):
            # Pairing relies on parallel session lists; skip user.
            continue
        paired: list[tuple[np.ndarray, np.ndarray]] = []
        for ks_raw, ms_raw in zip(ks_list, ms_list):
            ks_windows = make_windows(ks_raw, ks_window, ks_stride, True)
            ms_windows = make_windows(ms_raw, ms_window, ms_stride, True)
            n = min(len(ks_windows), len(ms_windows))
            for i in range(n):
                paired.append((ks_windows[i], ms_windows[i]))
        if paired:
            out[uid] = paired
    return out


class PairedKMTDataset(Dataset):
    """Flat (ks_window, ms_window, user_label) dataset."""

    def __init__(
        self,
        paired: dict[str, list[tuple[np.ndarray, np.ndarray]]],
        ks_seq_len: int,
        ms_seq_len: int,
    ) -> None:
        self.paired = {u: pairs for u, pairs in paired.items() if len(pairs) >= 2}
        self.user_ids = sorted(self.paired.keys())
        self.user_to_label = {u: i for i, u in enumerate(self.user_ids)}
        self.ks_seq_len = ks_seq_len
        self.ms_seq_len = ms_seq_len

        self._index: list[tuple[str, int]] = []
        for uid in self.user_ids:
            for i in range(len(self.paired[uid])):
                self._index.append((uid, i))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        uid, i = self._index[idx]
        ks, ms = self.paired[uid][i]
        ks_padded = pad_or_truncate(ks, self.ks_seq_len)
        ms_padded = pad_or_truncate(ms, self.ms_seq_len)
        return (
            torch.from_numpy(ks_padded),
            torch.from_numpy(ms_padded),
            self.user_to_label[uid],
        )

    def windows_per_user(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {u: [] for u in self.user_ids}
        for i, (uid, _) in enumerate(self._index):
            out[uid].append(i)
        return out


class PairedBalancedBatchSampler(Sampler[list[int]]):
    """Yield batches of K users x M paired-windows per user (size K*M)."""

    def __init__(
        self,
        dataset: PairedKMTDataset,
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
        eligible = [u for u, idxs in per_user.items() if len(idxs) >= self.M]
        if len(eligible) < self.K:
            raise ValueError(
                f"need at least {self.K} users with >= {self.M} paired windows; "
                f"got {len(eligible)}"
            )
        self.user_pool = eligible
        self.user_indices = {u: per_user[u] for u in eligible}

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
