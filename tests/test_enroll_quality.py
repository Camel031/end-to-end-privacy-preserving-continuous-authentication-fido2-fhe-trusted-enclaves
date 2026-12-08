"""Tests for the enrollment-quality gate.

A keystroke template is only as good as the sample it is built from.
A degenerate enrollment -- one key mashed, a pasted/synthetic block with
no timing variance, or too few events -- produces a junk template that
later accepts almost anything. The gate rejects those up front with a
clear message so the demo can't be seeded with a meaningless template.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.server.enroll_quality import assert_enrollment_quality


def _realistic(n: int = 20) -> np.ndarray:
    """A plausible human keystroke sample: varied keys, varied timing."""
    rng = np.random.default_rng(0)
    word = "thequickbrownfoxjumps"
    ks = np.zeros((n, 5), dtype=np.float32)
    for i in range(n):
        ks[i, 0] = 0.09 + rng.normal(0, 0.02)
        it = 0.16 + rng.normal(0, 0.04)
        ks[i, 1] = it
        ks[i, 2] = ks[i, 0] + it
        ks[i, 3] = ks[i, 0] + it
        ks[i, 4] = ord(word[i % len(word)])
    return ks


def test_realistic_sample_passes() -> None:
    assert_enrollment_quality(_realistic())  # must not raise


def test_too_few_events_rejected() -> None:
    with pytest.raises(ValueError, match="at least"):
        assert_enrollment_quality(_realistic(8), min_events=16)


def test_single_key_mash_rejected() -> None:
    """All events are the same key -> not a usable behavioural template."""
    ks = _realistic(20)
    ks[:, 4] = 65.0  # every key is 'A'
    with pytest.raises(ValueError, match="distinct keys"):
        assert_enrollment_quality(ks)


def test_too_few_distinct_keys_rejected() -> None:
    ks = _realistic(20)
    ks[:, 4] = np.tile([65.0, 66.0], 10)  # only 2 distinct keys
    with pytest.raises(ValueError, match="distinct keys"):
        assert_enrollment_quality(ks)


def test_constant_timing_rejected() -> None:
    """Zero timing variance == pasted / synthetic, not real typing."""
    ks = _realistic(20)
    ks[:, 0] = 0.1   # constant hold
    ks[:, 1] = 0.1   # constant inter
    ks[:, 2] = 0.1
    ks[:, 3] = 0.1
    with pytest.raises(ValueError, match="timing"):
        assert_enrollment_quality(ks)


def test_slow_but_varied_sample_passes() -> None:
    """A genuinely slow one-finger typist still has varied keys + timing;
    the gate must NOT reject them (slowness is a valid biometric, not a
    degenerate sample)."""
    rng = np.random.default_rng(1)
    word = "thequickbrownfoxjumps"
    n = 20
    ks = np.zeros((n, 5), dtype=np.float32)
    for i in range(n):
        ks[i, 0] = 0.35 + rng.normal(0, 0.08)   # long, varied holds
        it = 0.9 + rng.normal(0, 0.25)           # long, varied gaps
        ks[i, 1] = it
        ks[i, 2] = ks[i, 0] + it
        ks[i, 3] = ks[i, 0] + it
        ks[i, 4] = ord(word[i % len(word)])
    assert_enrollment_quality(ks)  # must not raise
