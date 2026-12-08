import numpy as np
import torch


def _toy_sessions(seq_len: int = 11, n_users: int = 3, n_sess: int = 5):
    rng = np.random.default_rng(0)
    sessions = {}
    for u in range(n_users):
        sessions[f"u{u}"] = []
        for _ in range(n_sess):
            arr = rng.uniform(0.1, 0.9, size=(seq_len, 5)).astype(np.float32)
            # ASCII feature is non-zero by construction
            sessions[f"u{u}"].append(arr)
    return sessions


def test_no_augment_is_deterministic():
    """Without augmentation, the same idx returns identical tensors across calls."""
    from src.data.triplet_sampler import TripletKeystrokeDataset

    sessions = _toy_sessions()
    ds = TripletKeystrokeDataset(sessions, sequence_length=16, augment=False)

    a1, p1, n1, *_ = ds[0]
    a2, p2, n2, *_ = ds[0]
    # Same anchor since same idx + augmentation off
    torch.testing.assert_close(a1, a2)


def test_augment_changes_anchor_features():
    """With augmentation, repeated calls perturb the anchor's timing features."""
    from src.data.triplet_sampler import TripletKeystrokeDataset

    sessions = _toy_sessions()
    ds = TripletKeystrokeDataset(
        sessions, sequence_length=16, augment=True, jitter_std=0.05,
    )

    np.random.seed(0)
    a1, *_ = ds[0]
    np.random.seed(1)
    a2, *_ = ds[0]
    assert not torch.allclose(a1, a2), "augmented samples should differ between calls"


def test_augment_preserves_ascii_feature():
    """Augmentation must not perturb feature index 4 (ASCII), since the model
    uses the all-zero criterion to detect padding and ASCII is the only
    guaranteed non-zero feature for real events."""
    from src.data.triplet_sampler import TripletKeystrokeDataset

    sessions = _toy_sessions()
    ds = TripletKeystrokeDataset(
        sessions, sequence_length=16, augment=True, jitter_std=0.5,
    )

    # Capture original ASCII column for first session of u0
    original = sessions["u0"][0][:, 4].copy()
    # Run augmentation many times; ASCII column should never differ
    for _ in range(20):
        out = ds._maybe_augment(sessions["u0"][0])
        np.testing.assert_array_equal(out[:, 4], original)


def test_augment_preserves_padding_positions():
    """Padded positions (all-zero rows) must remain all-zero after augmentation
    so the in-model padding detector continues to flag them correctly."""
    from src.data.triplet_sampler import TripletKeystrokeDataset

    sessions = _toy_sessions(seq_len=11)
    ds = TripletKeystrokeDataset(
        sessions, sequence_length=16, augment=True, jitter_std=0.2,
    )
    seq = sessions["u0"][0]
    # Build a padded version
    padded = np.zeros((16, 5), dtype=np.float32)
    padded[:11] = seq
    out = ds._maybe_augment(padded)
    np.testing.assert_array_equal(out[11:], 0.0)


def test_dataset_drops_users_with_fewer_than_two_windows():
    from src.data.triplet_sampler import TripletKeystrokeDataset
    import numpy as np

    sessions = {
        "loner": [np.random.rand(10, 5).astype(np.float32)],
        "ok": [np.random.rand(10, 5).astype(np.float32) for _ in range(3)],
    }
    ds = TripletKeystrokeDataset(sessions, sequence_length=10)

    assert "loner" not in ds.user_ids
    assert "ok" in ds.user_ids
    assert len(ds) == 3  # only the 3 sessions of "ok"
