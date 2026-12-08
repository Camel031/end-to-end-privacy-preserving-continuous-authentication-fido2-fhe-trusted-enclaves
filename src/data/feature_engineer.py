import numpy as np
from sklearn.preprocessing import MinMaxScaler


class ClipMinMaxScaler:
    """MinMax scaler that fits on percentile-clipped data.

    Plain ``MinMaxScaler`` lets a single rare outlier (e.g. a 53-second
    idle gap in a keystroke session) set ``data_max_``, which compresses
    every normal sub-second value into a sliver of [0, 1]. This variant
    clips each non-passthrough feature to its ``[100-p, p]`` percentile
    band before fitting/transforming, so the dynamic range tracks the
    inliers; genuine outliers saturate at 0 or 1 instead of dominating.

    sklearn-compatible on the surface used by ``transform_sessions`` and
    ``EnclaveEngine`` (``fit`` / ``transform`` on a 2-D array), so it is a
    drop-in replacement once pickled into a scaler bundle.
    """

    def __init__(self, clip_percentile: float) -> None:
        if not (50.0 < clip_percentile <= 100.0):
            raise ValueError(
                f"clip_percentile must be in (50, 100], got {clip_percentile}"
            )
        self.clip_percentile = float(clip_percentile)
        self.lo_: np.ndarray | None = None
        self.hi_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "ClipMinMaxScaler":
        arr = np.asarray(X, dtype=np.float64)
        hi_pct = self.clip_percentile
        lo_pct = 100.0 - self.clip_percentile
        self.hi_ = np.percentile(arr, hi_pct, axis=0)
        self.lo_ = np.percentile(arr, lo_pct, axis=0)
        # Guard against a constant (or near-constant) column: a zero-width
        # band would divide by zero in transform. Widen it minimally.
        span = self.hi_ - self.lo_
        degenerate = span <= 0.0
        if np.any(degenerate):
            self.hi_ = np.where(degenerate, self.lo_ + 1.0, self.hi_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.lo_ is None or self.hi_ is None:
            raise RuntimeError("ClipMinMaxScaler.transform called before fit")
        arr = np.asarray(X, dtype=np.float64)
        clipped = np.clip(arr, self.lo_, self.hi_)
        scaled = (clipped - self.lo_) / (self.hi_ - self.lo_)
        return scaled.astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def fit_scaler(
    sessions: dict[str, list[np.ndarray]],
    passthrough_columns: tuple[int, ...] = (),
    clip_percentile: float | None = None,
):
    """Fit a scaler on all keystrokes from the given sessions.

    `passthrough_columns` lists column indices that should NOT be scaled
    (used for categorical integer features like a key id that will be
    embedded later). The returned scaler is fit only on the remaining
    columns; pass the same `passthrough_columns` to `transform_sessions`.

    `clip_percentile` (e.g. 99.0): when set, fit a `ClipMinMaxScaler`
    that clips each feature to its `[100-p, p]` percentile band so rare
    outliers cannot compress the inlier range. None (default) keeps the
    legacy `MinMaxScaler` for backward compatibility.
    """
    pieces = [s for user_sessions in sessions.values() for s in user_sessions]
    if not pieces:
        raise ValueError("fit_scaler called with empty sessions dict")
    all_data = np.concatenate(pieces, axis=0)
    if passthrough_columns:
        fit_cols = [
            c for c in range(all_data.shape[1]) if c not in passthrough_columns
        ]
        fit_data = all_data[:, fit_cols]
    else:
        fit_data = all_data
    if clip_percentile is None:
        scaler = MinMaxScaler(feature_range=(0, 1))
    else:
        scaler = ClipMinMaxScaler(clip_percentile=clip_percentile)
    scaler.fit(fit_data)
    return scaler


def transform_sessions(
    sessions: dict[str, list[np.ndarray]],
    scaler: MinMaxScaler,
    passthrough_columns: tuple[int, ...] = (),
) -> dict[str, list[np.ndarray]]:
    """Apply a pre-fit scaler to every session.

    `passthrough_columns` must match what was passed to `fit_scaler`. The
    listed columns are copied through unchanged; all other columns are
    transformed via the scaler and reassembled to preserve original
    column order.
    """
    if not passthrough_columns:
        transformed: dict[str, list[np.ndarray]] = {}
        for subject, user_sessions in sessions.items():
            transformed[subject] = [
                scaler.transform(s).astype(np.float32) for s in user_sessions
            ]
        return transformed
    transformed = {}
    for subject, user_sessions in sessions.items():
        scaled_list = []
        for arr in user_sessions:
            n_cols = arr.shape[1]
            fit_cols = [c for c in range(n_cols) if c not in passthrough_columns]
            scaled_part = scaler.transform(arr[:, fit_cols])
            full = np.empty_like(arr, dtype=np.float32)
            for new_i, orig_i in enumerate(fit_cols):
                full[:, orig_i] = scaled_part[:, new_i]
            for c in passthrough_columns:
                full[:, c] = arr[:, c]
            scaled_list.append(full)
        transformed[subject] = scaled_list
    return transformed


def normalize_sessions(
    sessions: dict[str, list[np.ndarray]],
) -> dict[str, list[np.ndarray]]:
    """Fit and apply MinMaxScaler on the same sessions dict.

    Convenience wrapper for the non-split path. For subject-disjoint
    training, fit the scaler on the train split with `fit_scaler` and
    apply to val/test with `transform_sessions` to avoid leakage.
    """
    scaler = fit_scaler(sessions)
    return transform_sessions(sessions, scaler)


def pad_or_truncate(
    sequence: np.ndarray,
    target_len: int,
) -> np.ndarray:
    """Pad with zeros or truncate a sequence to target_len.

    Args:
        sequence: shape (seq_len, num_features)
        target_len: desired sequence length

    Returns:
        array of shape (target_len, num_features)
    """
    current_len, num_features = sequence.shape

    if current_len >= target_len:
        return sequence[:target_len].copy()

    padded = np.zeros((target_len, num_features), dtype=sequence.dtype)
    padded[:current_len] = sequence
    return padded
