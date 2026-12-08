"""Slice variable-length keystroke sessions into fixed-length training windows.

Aalto's free-text test_sections have lengths in the 30-100 range. We
slice each test_section into windows of `window_size` keystrokes with
`stride` step, optionally including right-padded remainder windows so
the tail of a section is not wasted.

The padding mask in `TransformerBiEncoder` (commit 85c3fc3f) treats any
all-zero row as padding, so padded remainder windows behave correctly
at training and inference time without further plumbing.
"""
from __future__ import annotations

import numpy as np


def make_windows(
    sequence: np.ndarray,
    window_size: int,
    stride: int,
    pad_remainder: bool = True,
) -> list[np.ndarray]:
    """Slice one (n, num_features) sequence into windows.

    Args:
        sequence: shape (n_keystrokes, num_features), already feature-extracted.
        window_size: number of keystrokes per window.
        stride: step between window starts.
        pad_remainder: if True, also emit stride-aligned windows whose start
            position is beyond `n - window_size`. These windows are right-padded
            with zeros so their shape matches `(window_size, num_features)`.

    Returns:
        List of arrays, each of shape (window_size, num_features). Empty list
        if the sequence has fewer than `window_size` keystrokes and
        `pad_remainder` is False.
    """
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive")

    n, num_features = sequence.shape
    out: list[np.ndarray] = []

    if pad_remainder:
        # Emit at every stride position with at least one real keystroke.
        upper = n
    else:
        # Only emit starts where the full window fits.
        upper = n - window_size + 1

    for start in range(0, upper, stride):
        end = min(start + window_size, n)
        real_len = end - start
        if real_len == window_size:
            out.append(sequence[start:end].copy())
        else:
            window = np.zeros((window_size, num_features), dtype=sequence.dtype)
            window[:real_len] = sequence[start:end]
            out.append(window)

    return out


def window_sessions(
    sessions: dict[str, list[np.ndarray]],
    window_size: int,
    stride: int,
    pad_remainder: bool = True,
) -> dict[str, list[np.ndarray]]:
    """Apply `make_windows` to every test_section of every user.

    Users left with zero windows after slicing are dropped from the output.
    """
    out: dict[str, list[np.ndarray]] = {}
    for uid, sects in sessions.items():
        windows: list[np.ndarray] = []
        for sect in sects:
            windows.extend(make_windows(sect, window_size, stride, pad_remainder))
        if windows:
            out[uid] = windows
    return out
