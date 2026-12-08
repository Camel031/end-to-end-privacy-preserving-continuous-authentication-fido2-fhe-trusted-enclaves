import numpy as np
import pytest

from src.data.dataset_split import (
    load_split_index,
    save_split_index,
    split_sessions,
    split_users,
)


def test_split_users_disjoint_and_complete():
    users = [f"u{i}" for i in range(20)]
    train, val, test = split_users(users, train_ratio=0.7, val_ratio=0.15, seed=0)
    assert set(train) | set(val) | set(test) == set(users)
    assert not (set(train) & set(val))
    assert not (set(train) & set(test))
    assert not (set(val) & set(test))
    assert len(train) + len(val) + len(test) == len(users)


def test_split_users_deterministic_seed():
    users = [f"u{i}" for i in range(30)]
    a = split_users(users, seed=7)
    b = split_users(users, seed=7)
    assert a == b
    c = split_users(users, seed=8)
    assert a != c


def test_split_users_rejects_invalid_ratios():
    users = [f"u{i}" for i in range(10)]
    with pytest.raises(ValueError):
        split_users(users, train_ratio=0.0)
    with pytest.raises(ValueError):
        split_users(users, train_ratio=0.6, val_ratio=0.5)


def test_split_sessions_preserves_data():
    sessions = {
        f"u{i}": [np.random.randn(8, 5).astype(np.float32) for _ in range(3)]
        for i in range(10)
    }
    train, val, test, idx = split_sessions(sessions, seed=1)
    for split_dict, name in [(train, "train"), (val, "val"), (test, "test")]:
        for uid in split_dict:
            assert uid in idx[name]
            assert len(split_dict[uid]) == len(sessions[uid])


def test_save_load_split_index_roundtrip(tmp_path):
    idx = {"train": ["a", "b"], "val": ["c"], "test": ["d", "e"]}
    path = tmp_path / "splits.json"
    save_split_index(idx, path)
    assert load_split_index(path) == idx


def test_split_sessions_handles_many_users_few_sessions():
    from src.data.dataset_split import split_sessions
    import numpy as np

    sessions = {
        f"u{i:04d}": [
            np.random.rand(8, 5).astype(np.float32) for _ in range(np.random.randint(2, 5))
        ]
        for i in range(200)
    }
    train, val, test, idx = split_sessions(sessions, train_ratio=0.7, val_ratio=0.15, seed=42)

    # All users accounted for
    assert len(train) + len(val) + len(test) == 200
    # Subject-disjoint
    assert set(train).isdisjoint(set(val))
    assert set(train).isdisjoint(set(test))
    assert set(val).isdisjoint(set(test))


def test_split_sessions_deterministic_under_same_seed():
    from src.data.dataset_split import split_sessions
    import numpy as np

    sessions = {
        f"u{i:03d}": [np.random.rand(8, 5).astype(np.float32) for _ in range(3)]
        for i in range(50)
    }
    a = split_sessions(sessions, 0.7, 0.15, seed=42)
    b = split_sessions(sessions, 0.7, 0.15, seed=42)

    assert sorted(a[0].keys()) == sorted(b[0].keys())
    assert sorted(a[1].keys()) == sorted(b[1].keys())
    assert sorted(a[2].keys()) == sorted(b[2].keys())
