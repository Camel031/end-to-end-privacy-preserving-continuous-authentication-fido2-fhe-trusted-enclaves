import numpy as np
import pytest
import torch


def _make_sessions(num_users: int, windows_per_user: int, seq_len: int = 10) -> dict:
    return {
        f"u{i:03d}": [
            np.random.rand(seq_len, 5).astype(np.float32) + 0.1
            for _ in range(windows_per_user)
        ]
        for i in range(num_users)
    }


def test_window_dataset_yields_window_and_label():
    from src.data.balanced_sampler import WindowKeystrokeDataset

    sessions = _make_sessions(num_users=4, windows_per_user=3)
    ds = WindowKeystrokeDataset(sessions, sequence_length=12)

    assert len(ds) == 12  # 4 users × 3 windows
    window, label = ds[0]
    assert window.shape == (12, 5)
    assert isinstance(label, int)
    assert 0 <= label < 4


def test_window_dataset_drops_users_with_one_window():
    from src.data.balanced_sampler import WindowKeystrokeDataset

    sessions = _make_sessions(num_users=4, windows_per_user=3)
    sessions["loner"] = [np.random.rand(10, 5).astype(np.float32) + 0.1]
    ds = WindowKeystrokeDataset(sessions, sequence_length=12)

    assert "loner" not in ds.user_ids
    assert len(ds) == 12


def test_balanced_sampler_yields_correct_batch_shape():
    from src.data.balanced_sampler import (
        BalancedBatchSampler,
        WindowKeystrokeDataset,
    )

    sessions = _make_sessions(num_users=20, windows_per_user=10)
    ds = WindowKeystrokeDataset(sessions, sequence_length=12)
    sampler = BalancedBatchSampler(
        ds, num_users_per_batch=4, num_windows_per_user=3, num_batches=5, seed=0,
    )

    batches = list(sampler)
    assert len(batches) == 5
    for batch in batches:
        assert len(batch) == 12  # K*M = 4*3
        # Confirm K distinct users with M windows each
        labels = [ds[i][1] for i in batch]
        unique_labels = set(labels)
        assert len(unique_labels) == 4
        for label in unique_labels:
            assert labels.count(label) == 3


def test_balanced_sampler_rejects_too_small_dataset():
    from src.data.balanced_sampler import (
        BalancedBatchSampler,
        WindowKeystrokeDataset,
    )

    sessions = _make_sessions(num_users=3, windows_per_user=10)
    ds = WindowKeystrokeDataset(sessions, sequence_length=12)
    with pytest.raises(ValueError, match="users with"):
        BalancedBatchSampler(ds, num_users_per_batch=4, num_windows_per_user=3)


def test_balanced_sampler_rejects_users_with_too_few_windows():
    """User with M-1 windows should be excluded; if not enough remain, raise."""
    from src.data.balanced_sampler import (
        BalancedBatchSampler,
        WindowKeystrokeDataset,
    )

    sessions = _make_sessions(num_users=10, windows_per_user=2)
    ds = WindowKeystrokeDataset(sessions, sequence_length=12)
    # Need M=4 windows per user but each user has only 2 -> all excluded
    with pytest.raises(ValueError):
        BalancedBatchSampler(ds, num_users_per_batch=4, num_windows_per_user=4)


def test_balanced_sampler_minimum_param_validation():
    from src.data.balanced_sampler import (
        BalancedBatchSampler,
        WindowKeystrokeDataset,
    )

    sessions = _make_sessions(num_users=10, windows_per_user=10)
    ds = WindowKeystrokeDataset(sessions, sequence_length=12)
    with pytest.raises(ValueError):
        BalancedBatchSampler(ds, num_users_per_batch=1, num_windows_per_user=4)
    with pytest.raises(ValueError):
        BalancedBatchSampler(ds, num_users_per_batch=4, num_windows_per_user=1)


def test_balanced_sampler_seed_determinism():
    from src.data.balanced_sampler import (
        BalancedBatchSampler,
        WindowKeystrokeDataset,
    )

    sessions = _make_sessions(num_users=20, windows_per_user=5)
    ds = WindowKeystrokeDataset(sessions, sequence_length=12)

    a = list(BalancedBatchSampler(ds, 4, 3, num_batches=10, seed=7))
    b = list(BalancedBatchSampler(ds, 4, 3, num_batches=10, seed=7))
    assert a == b

    c = list(BalancedBatchSampler(ds, 4, 3, num_batches=10, seed=8))
    assert a != c


def test_balanced_sampler_with_dataloader_default_collate():
    """Verify the batches play nicely with torch DataLoader default_collate."""
    from torch.utils.data import DataLoader
    from src.data.balanced_sampler import (
        BalancedBatchSampler,
        WindowKeystrokeDataset,
    )

    sessions = _make_sessions(num_users=10, windows_per_user=6)
    ds = WindowKeystrokeDataset(sessions, sequence_length=12)
    sampler = BalancedBatchSampler(
        ds, num_users_per_batch=3, num_windows_per_user=4, num_batches=2, seed=0,
    )
    loader = DataLoader(ds, batch_sampler=sampler)

    batches = list(loader)
    assert len(batches) == 2
    for windows, labels in batches:
        assert windows.shape == (12, 12, 5)  # K*M=12, seq_len=12, num_features=5
        assert labels.shape == (12,)
        assert isinstance(windows, torch.Tensor)
        assert isinstance(labels, torch.Tensor)
