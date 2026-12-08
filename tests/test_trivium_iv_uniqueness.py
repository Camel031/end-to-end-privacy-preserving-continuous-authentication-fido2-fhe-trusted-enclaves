"""M3: the enclave must reject Trivium keystream (key, IV) reuse.

Trivium's keystream is a deterministic function of (key, IV). Reusing a pair
lets a host that captured two transcipher ciphertexts XOR them and recover the
XOR of the two plaintext embeddings. The enclave therefore rejects any (key,
IV) pair it has already accepted, independent of how the key is delivered.
"""
from __future__ import annotations

import pytest


def test_first_use_ok_then_reuse_rejected():
    from src.enclave import worker as w
    w._seen_trivium_iv.clear()
    key = b"\x01" * 10
    iv = b"\x02" * 10
    w._check_trivium_iv_unique(key, iv)  # first use is fine
    with pytest.raises(w.ProtocolError):
        w._check_trivium_iv_unique(key, iv)  # exact reuse -> rejected


def test_distinct_iv_same_key_ok():
    from src.enclave import worker as w
    w._seen_trivium_iv.clear()
    key = b"\x01" * 10
    w._check_trivium_iv_unique(key, b"\xaa" * 10)
    w._check_trivium_iv_unique(key, b"\xbb" * 10)  # different IV -> fine
