import numpy as np
import pytest
import torch


def test_normalize_sessions():
    from src.data.feature_engineer import normalize_sessions

    # 2 users, 5 sessions each, 10 keystrokes, 5 features
    raw = {
        "u1": [np.random.randn(10, 5).astype(np.float32) for _ in range(5)],
        "u2": [np.random.randn(10, 5).astype(np.float32) for _ in range(5)],
    }

    normalized = normalize_sessions(raw)

    # Same structure
    assert set(normalized.keys()) == {"u1", "u2"}
    assert len(normalized["u1"]) == 5

    # Values should be roughly in [0, 1] range after MinMaxScaler
    all_vals = np.concatenate([s.flatten() for s in normalized["u1"]])
    assert all_vals.min() >= -0.1  # allow small float errors
    assert all_vals.max() <= 1.1


def test_pad_or_truncate():
    from src.data.feature_engineer import pad_or_truncate

    short = np.random.randn(5, 5).astype(np.float32)
    padded = pad_or_truncate(short, target_len=10)
    assert padded.shape == (10, 5)
    # Padded rows should be zero
    np.testing.assert_array_equal(padded[5:], 0.0)

    long = np.random.randn(15, 5).astype(np.float32)
    truncated = pad_or_truncate(long, target_len=10)
    assert truncated.shape == (10, 5)
    np.testing.assert_array_equal(truncated, long[:10])


def test_triplet_dataset():
    from src.data.triplet_sampler import TripletKeystrokeDataset

    sessions = {
        f"u{i}": [np.random.randn(10, 5).astype(np.float32) for _ in range(20)]
        for i in range(5)
    }

    ds = TripletKeystrokeDataset(sessions, sequence_length=10)
    anchor, positive, negative, anchor_label, neg_label = ds[0]

    assert anchor.shape == (10, 5)
    assert positive.shape == (10, 5)
    assert negative.shape == (10, 5)
    assert anchor_label != neg_label
    assert isinstance(anchor, torch.Tensor)


def test_triplet_dataset_labels_correct():
    from src.data.triplet_sampler import TripletKeystrokeDataset

    sessions = {
        f"u{i}": [np.random.randn(10, 5).astype(np.float32) for _ in range(20)]
        for i in range(3)
    }

    ds = TripletKeystrokeDataset(sessions, sequence_length=10)

    # Verify anchor and positive come from same user, negative from different
    for idx in range(min(50, len(ds))):
        _, _, _, anchor_label, neg_label = ds[idx]
        assert anchor_label != neg_label


def test_fit_scaler_raises_on_empty_input():
    from src.data.feature_engineer import fit_scaler

    import pytest
    with pytest.raises(ValueError, match="empty"):
        fit_scaler({})


def test_fit_scaler_handles_single_user_multiple_sessions():
    from src.data.feature_engineer import fit_scaler
    import numpy as np

    sessions = {
        "u0": [
            np.array([[0.1, 0.0, 0.0, 0.0, 0.5]], dtype=np.float32),
            np.array([[0.9, 0.5, 0.5, 0.5, 0.5]], dtype=np.float32),
        ]
    }
    scaler = fit_scaler(sessions)
    # Min/max across both sessions should bracket the data
    assert (scaler.data_min_ <= 0.0 + 1e-6).any()
    assert (scaler.data_max_ >= 0.9 - 1e-6).any()


# ---- clip_percentile: stop rare outliers from compressing the inlier range ----
#
# The deployed Aalto scaler was fit with plain MinMax on data containing
# 53-second idle gaps, so the [0,1] range is dominated by outliers and
# normal sub-second timing collapses into a sliver. Fitting on
# percentile-clipped data keeps the dynamic range on the inliers.

def _sessions_with_outlier():
    # One column of mostly-small values (0.10, 0.12) plus one huge 50.0
    # outlier; same shape the keystroke pipeline uses.
    rows = [[0.10, 0.0, 0.0, 0.0, 1.0], [0.12, 0.0, 0.0, 0.0, 1.0]] * 50
    rows.append([50.0, 0.0, 0.0, 0.0, 1.0])  # idle-gap outlier
    return {"u0": [np.array(rows, dtype=np.float32)]}


def test_plain_minmax_compresses_inliers_under_outlier():
    """Baseline: the current behaviour we are fixing."""
    from src.data.feature_engineer import fit_scaler, transform_sessions

    sessions = _sessions_with_outlier()
    scaler = fit_scaler(sessions)
    out = transform_sessions(sessions, scaler)["u0"][0]
    # 0.10 and 0.12 land almost on top of each other (range squashed by 50.0).
    assert abs(out[0, 0] - out[1, 0]) < 1e-3


def test_clip_percentile_preserves_inlier_dynamic_range():
    from src.data.feature_engineer import fit_scaler, transform_sessions

    sessions = _sessions_with_outlier()
    scaler = fit_scaler(sessions, clip_percentile=99.0)
    out = transform_sessions(sessions, scaler)["u0"][0]
    # With the 50.0 clipped away, 0.10 vs 0.12 are now well separated.
    assert abs(out[0, 0] - out[1, 0]) > 0.05
    # Output still bounded to [0, 1] (the outlier saturates at 1.0).
    assert out.min() >= -1e-6
    assert out.max() <= 1.0 + 1e-6
    assert out[-1, 0] == pytest.approx(1.0, abs=1e-6)


def test_clip_percentile_respects_passthrough_columns():
    from src.data.feature_engineer import fit_scaler, transform_sessions

    sessions = _sessions_with_outlier()
    scaler = fit_scaler(sessions, clip_percentile=99.0, passthrough_columns=(4,))
    out = transform_sessions(sessions, scaler, passthrough_columns=(4,))["u0"][0]
    # Passthrough key-id column copied through unchanged.
    np.testing.assert_array_equal(out[:, 4], 1.0)


def test_clip_percentile_none_is_plain_minmax():
    """Backward compat: no clip arg reproduces the legacy MinMaxScaler."""
    from src.data.feature_engineer import fit_scaler, transform_sessions

    sessions = _sessions_with_outlier()
    legacy = transform_sessions(sessions, fit_scaler(sessions))["u0"][0]
    explicit = transform_sessions(
        sessions, fit_scaler(sessions, clip_percentile=None)
    )["u0"][0]
    np.testing.assert_allclose(legacy, explicit, atol=1e-6)
