"""Enrollment-quality gate for the keystroke biometric path.

A behavioural template is only as discriminative as the sample it was
built from. Degenerate enrollments -- a single key mashed, a
pasted/synthetic block with no timing variance, or too few events --
produce a template that later accepts almost any input. This module
rejects those before they reach the encoder, so the demo cannot be
seeded with a meaningless template.

The gate deliberately accepts a genuinely slow / one-finger typist: slow
typing is a valid behavioural signature (varied keys, varied timing),
not a degenerate sample. It only fires on inputs that are structurally
not real typing.
"""
from __future__ import annotations

import numpy as np

# Feature columns produced by the browser / aalto_loader:
# [hold, inter, press_lat, release_lat, key_id]
_COL_HOLD = 0
_COL_INTER = 1
_COL_KEY_ID = 4

DEFAULT_MIN_EVENTS = 16
DEFAULT_MIN_DISTINCT_KEYS = 4
# Floor on the standard deviation (seconds) of hold and inter-key times.
# Real human typing always jitters well above this; a value at or below
# it means constant/synthetic timing.
DEFAULT_MIN_TIMING_STD = 1e-3


def assert_enrollment_quality(
    raw: np.ndarray,
    *,
    min_events: int = DEFAULT_MIN_EVENTS,
    min_distinct_keys: int = DEFAULT_MIN_DISTINCT_KEYS,
    min_timing_std: float = DEFAULT_MIN_TIMING_STD,
) -> None:
    """Raise ``ValueError`` if ``raw`` is not a usable enrollment sample.

    ``raw`` is the (n_events, 5) keystroke feature matrix. Checks, in
    order: enough events, enough distinct keys (not a single-key mash),
    and non-constant timing (not a paste / synthetic block).
    """
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 5:
        raise ValueError(
            f"enrollment sample must be (n_events, 5), got shape {arr.shape}"
        )
    n = arr.shape[0]
    if n < min_events:
        raise ValueError(
            f"enrollment needs at least {min_events} keystrokes, got {n}; "
            f"keep typing so the template captures your rhythm"
        )

    distinct_keys = int(np.unique(np.round(arr[:, _COL_KEY_ID]).astype(np.int64)).size)
    if distinct_keys < min_distinct_keys:
        raise ValueError(
            f"enrollment uses only {distinct_keys} distinct keys "
            f"(need >= {min_distinct_keys}); mashing one or two keys does "
            f"not capture a typing rhythm"
        )

    hold_std = float(np.std(arr[:, _COL_HOLD]))
    inter_std = float(np.std(arr[:, _COL_INTER]))
    if hold_std < min_timing_std and inter_std < min_timing_std:
        raise ValueError(
            "enrollment timing is constant (hold/inter variance ~0); this "
            "looks pasted or synthetic, not live typing"
        )
