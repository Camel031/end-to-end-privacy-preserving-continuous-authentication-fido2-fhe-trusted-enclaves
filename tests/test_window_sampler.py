import numpy as np
import pytest


def test_make_windows_basic_slicing():
    from src.data.window_sampler import make_windows

    seq = np.arange(20).reshape(20, 1).astype(np.float32) + 0.1  # 20 keystrokes, 1 feat
    windows = make_windows(seq, window_size=8, stride=4, pad_remainder=False)

    # Expected windows starting at indices 0, 4, 8, 12 (indices 16 has only 4 left)
    assert len(windows) == 4
    assert windows[0].shape == (8, 1)
    assert windows[0][0, 0] == pytest.approx(0.1)
    assert windows[1][0, 0] == pytest.approx(4.1)
    assert windows[3][0, 0] == pytest.approx(12.1)


def test_make_windows_includes_remainder_when_padded():
    from src.data.window_sampler import make_windows

    seq = np.arange(10).reshape(10, 1).astype(np.float32) + 0.1
    windows = make_windows(seq, window_size=8, stride=4, pad_remainder=True)

    # Windows at 0, 4, then a final padded window starting at 8 (only 2 real)
    assert len(windows) == 3
    last = windows[-1]
    assert last.shape == (8, 1)
    assert last[0, 0] == pytest.approx(8.1)
    assert last[1, 0] == pytest.approx(9.1)
    # Padded with zeros after the two real keystrokes
    assert (last[2:] == 0).all()


def test_make_windows_drops_short_when_no_padding():
    from src.data.window_sampler import make_windows

    seq = np.arange(5).reshape(5, 1).astype(np.float32) + 0.1
    windows = make_windows(seq, window_size=8, stride=4, pad_remainder=False)

    assert windows == []


def test_window_sessions_replaces_each_section_with_its_windows():
    from src.data.window_sampler import window_sessions

    sessions = {
        "u0": [
            np.arange(20).reshape(20, 1).astype(np.float32) + 0.1,
            np.arange(10).reshape(10, 1).astype(np.float32) + 100.1,
        ],
        "u1": [
            np.arange(15).reshape(15, 1).astype(np.float32) + 200.1,
        ],
    }
    out = window_sessions(sessions, window_size=8, stride=4, pad_remainder=False)

    # u0 first section (20) yields 4 windows; second section (10) yields 1; total 5
    # u1 (15) yields 2 windows
    assert len(out["u0"]) == 5
    assert len(out["u1"]) == 2
    # Each window has the right shape
    assert all(w.shape == (8, 1) for w in out["u0"])


def test_window_sessions_drops_users_left_with_no_windows():
    from src.data.window_sampler import window_sessions

    sessions = {
        "tooshort": [np.arange(3).reshape(3, 1).astype(np.float32) + 0.1],
        "ok": [np.arange(20).reshape(20, 1).astype(np.float32) + 0.1],
    }
    out = window_sessions(sessions, window_size=8, stride=4, pad_remainder=False)

    assert "tooshort" not in out
    assert "ok" in out
