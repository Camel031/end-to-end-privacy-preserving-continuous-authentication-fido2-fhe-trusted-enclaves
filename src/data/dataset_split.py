"""Subject-disjoint train/val/test split for keystroke sessions.

Splits users (subjects) into disjoint groups so that the same user never
appears in more than one split. Required for honest generalization
evaluation of biometric verification models.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np


def split_users(
    user_ids: list[str],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[str], list[str], list[str]]:
    """Partition user_ids into (train, val, test) disjoint lists.

    test_ratio is implied as 1 - train_ratio - val_ratio.

    Args:
        user_ids: full list of subject identifiers
        train_ratio: fraction of users assigned to training
        val_ratio: fraction of users assigned to validation
        seed: RNG seed for reproducible splits

    Returns:
        (train_users, val_users, test_users)
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError(
            f"train_ratio + val_ratio must be < 1, "
            f"got {train_ratio + val_ratio}"
        )

    sorted_ids = sorted(user_ids)
    rng = random.Random(seed)
    shuffled = sorted_ids.copy()
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    # Guarantee at least one user per non-empty split
    n_train = max(1, n_train)
    n_val = max(1, n_val) if val_ratio > 0 else 0
    if n_train + n_val >= n:
        raise ValueError(
            f"Split leaves no test users: n={n}, "
            f"n_train={n_train}, n_val={n_val}"
        )

    train_users = sorted(shuffled[:n_train])
    val_users = sorted(shuffled[n_train : n_train + n_val])
    test_users = sorted(shuffled[n_train + n_val :])
    return train_users, val_users, test_users


def split_sessions(
    sessions: dict[str, list[np.ndarray]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[
    dict[str, list[np.ndarray]],
    dict[str, list[np.ndarray]],
    dict[str, list[np.ndarray]],
    dict[str, list[str]],
]:
    """Subject-disjoint split of a sessions dict.

    Returns:
        (train_sessions, val_sessions, test_sessions, split_index)
        where split_index = {"train": [...], "val": [...], "test": [...]}
    """
    train_users, val_users, test_users = split_users(
        list(sessions.keys()), train_ratio, val_ratio, seed
    )
    train_sessions = {u: sessions[u] for u in train_users}
    val_sessions = {u: sessions[u] for u in val_users}
    test_sessions = {u: sessions[u] for u in test_users}
    split_index = {
        "train": train_users,
        "val": val_users,
        "test": test_users,
    }
    return train_sessions, val_sessions, test_sessions, split_index


def save_split_index(split_index: dict[str, list[str]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(split_index, f, indent=2)


def load_split_index(path: Path) -> dict[str, list[str]]:
    with open(path) as f:
        return json.load(f)
