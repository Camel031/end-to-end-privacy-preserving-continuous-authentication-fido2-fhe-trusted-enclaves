"""Fast (no-ONNX) parity tests for the N-modal fusion math.

Guards that the generalized ``_fuse_n`` reproduces the historical 2-modal
concat-renormalise fusion byte-for-byte, and that 4-modal fusion yields a
512-d unit vector. Milliseconds; the slow end-to-end enroll/authenticate
parity lives in test_mobile_engine.py.
"""
from __future__ import annotations

import numpy as np

from src.server.mobile_engine import _fuse, _fuse_n, _renorm


def _legacy_2modal_fuse(ks: np.ndarray, accel: np.ndarray) -> np.ndarray:
    v = np.concatenate([0.7 * ks, 0.3 * accel])
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return v.astype(np.float32)
    return (v / norm).astype(np.float32)


def test_fuse_n_matches_legacy_2modal():
    rng = np.random.default_rng(0)
    for _ in range(20):
        ks = rng.standard_normal(128).astype(np.float32)
        accel = rng.standard_normal(128).astype(np.float32)
        ref = _legacy_2modal_fuse(ks, accel)
        got = _fuse_n([ks, accel], [0.7, 0.3])
        assert got.shape == (256,)
        assert np.allclose(got, ref, atol=1e-6), float(np.abs(got - ref).max())
        assert np.allclose(_fuse(ks, accel), ref, atol=1e-6)


def test_fuse_n_4modal_is_unit_512d():
    rng = np.random.default_rng(1)
    embs = [rng.standard_normal(128).astype(np.float32) for _ in range(4)]
    got = _fuse_n(embs, [0.25, 0.25, 0.25, 0.25])
    assert got.shape == (512,)
    assert np.isclose(float(np.linalg.norm(got)), 1.0, atol=1e-5)


def test_fuse_n_weight_order_matters():
    rng = np.random.default_rng(2)
    a = rng.standard_normal(128).astype(np.float32)
    b = rng.standard_normal(128).astype(np.float32)
    assert not np.allclose(_fuse_n([a, b], [0.7, 0.3]), _fuse_n([a, b], [0.3, 0.7]))
