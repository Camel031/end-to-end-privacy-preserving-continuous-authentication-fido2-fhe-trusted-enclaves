"""Stepwise relay verification for Solution 2.

Drives a full 2-party comparison by shuttling message batches between two
``RelaySession`` objects one ``pump`` at a time (the host-relayed deployment
model), WITHOUT ``asyncio.gather``. This proves the enclave's suspended-coroutine
relay survives across discrete RPC ops, which the in-process gather test does not
exercise.
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))
try:
    from src.fhe import secure_compare as sc
    from src.fhe.secure_compare_relay import (
        RelaySession, drive_local, run_secure_compare, encode_batch, decode_batch,
        serialize_public_schemes, deserialize_public_schemes)
except Exception:  # running with src/ on path
    from fhe import secure_compare as sc
    from fhe.secure_compare_relay import (
        RelaySession, drive_local, run_secure_compare, encode_batch, decode_batch,
        serialize_public_schemes, deserialize_public_schemes)


def test_encode_decode_batch_roundtrip():
    batch = {"step_1": b"\x00\x01\xfe", "schemes": b"abc", "empty": b""}
    assert decode_batch(encode_batch(batch)) == batch
    assert decode_batch(b"") == {}


def test_public_schemes_handshake_roundtrip():
    """The server gets the public schemes serialized once at startup; a full
    comparison must still verify when the server's Initiator uses the
    round-tripped schemes (its enc_y must match the enclave's reused keypair)."""
    full = sc.generate_keyholder_schemes(l_bits=L, **KW)
    pub_wire = serialize_public_schemes(*sc.derive_initiator_schemes(*full))
    pub = deserialize_public_schemes(pub_wire)
    assert sc.initiator_has_no_secret_key(pub[0])
    assert _verdict(100, 200, full, pub) == 1   # 100 <= 200, server schemes from the wire
    assert _verdict(300, 200, full, pub) == 0   # 300 >  200

K = sc.DEFAULT_K
MASK_BITS = sc.DEFAULT_MASK_BITS
L = sc.comparison_bit_length(MASK_BITS)
KW = dict(key_length_paillier=1024, v_bits_dgk=160, n_bits_dgk=512)


def _verdict(d: int, y: int, full, pub) -> int:
    enclave = RelaySession(lambda comm: sc.keyholder_compare(
        comm, l_bits=L, d_share=d, scheme_paillier=full[0], scheme_dgk=full[1],
        other_party="server", session_id=1))
    server = RelaySession(lambda comm: sc.initiator_compare(
        comm, l_bits=L, y_value=y, scheme_paillier=pub[0], scheme_dgk=pub[1],
        other_party="enclave", session_id=1))
    return int(drive_local(enclave, server))


def test_relay_drives_full_comparison_stepwise():
    full = sc.generate_keyholder_schemes(l_bits=L, **KW)
    pub = sc.derive_initiator_schemes(*full)
    assert _verdict(100, 200, full, pub) == 1   # 100 <= 200
    assert _verdict(300, 200, full, pub) == 0   # 300 >  200
    assert _verdict(200, 200, full, pub) == 1   # 200 <= 200 (boundary)
    # reuse the same schemes across all three -> keygen amortized


class _LocalEnclave:
    """In-process stand-in for the enclave KeyHolder transport (no CKKS/FIDO):
    ``ct_blinded`` carries the integer share d; signature is omitted."""

    def __init__(self, full):
        self._full = full
        self._sessions: dict[int, RelaySession] = {}

    def compare_init(self, ct_blinded, nonce_hex, session_id, *, user_id=""):
        d = ct_blinded
        sess = RelaySession(lambda comm: sc.keyholder_compare(
            comm, l_bits=L, d_share=d, scheme_paillier=self._full[0],
            scheme_dgk=self._full[1], other_party="server", session_id=1))
        sess.start()
        self._sessions[session_id] = sess
        batch = sess.pump()
        return batch, sess.done, (sess.result() if sess.done else None), None

    def compare_round(self, session_id, batch):
        sess = self._sessions[session_id]
        sess.deliver(batch)
        out = sess.pump()
        done = sess.done
        return out, done, (sess.result() if done else None), None


class _LocalServer:
    """In-process stand-in for the VM2 Initiator transport; ``y`` per session."""

    def __init__(self, pub, y_by_session):
        self._pub = pub
        self._y = y_by_session
        self._sessions: dict[int, RelaySession] = {}

    def compare_init(self, session_id, batch):
        y = self._y[session_id]
        sess = RelaySession(lambda comm: sc.initiator_compare(
            comm, l_bits=L, y_value=y, scheme_paillier=self._pub[0],
            scheme_dgk=self._pub[1], other_party="enclave", session_id=1))
        sess.start()
        self._sessions[session_id] = sess
        sess.deliver(batch)
        return sess.pump(), sess.done

    def compare_round(self, session_id, batch):
        sess = self._sessions[session_id]
        sess.deliver(batch)
        return sess.pump(), sess.done


def test_no_thread_leak_across_comparisons():
    """The no-background-workers patch must hold: each TNO scheme otherwise boots
    daemon generation_worker threads that the GC can never reclaim (the worker
    refs its scheme), leaking ~2-4 threads per comparison. Under SGX that
    exhausts TCS/EPC and degrades latency monotonically (5s->35s observed)."""
    import threading
    import time
    full = sc.generate_keyholder_schemes(l_bits=L, **KW)
    pub = sc.derive_initiator_schemes(*full)
    base = threading.active_count()
    for i in range(12):
        assert _verdict(100 + i, 200, full, pub) == 1
    time.sleep(0.3)
    grew = threading.active_count() - base
    assert grew <= 1, f"thread leak: +{grew} live threads over 12 comparisons"


def test_schemes_still_randomize_without_workers():
    """Synchronous randomness (no precompute workers) must still randomize: the
    same plaintext must encrypt to different ciphertexts, or semantic security is
    broken (the host could distinguish relayed messages)."""
    from tno.mpc.communication import Serialization
    full = sc.generate_keyholder_schemes(l_bits=L, **KW)
    p = full[0]
    a = Serialization.pack(p.encrypt(5), msg_id="r", use_pickle=False)
    b = Serialization.pack(p.encrypt(5), msg_id="r", use_pickle=False)
    assert a != b, "same plaintext encrypts identically -- randomization is broken"


def test_run_secure_compare_host_loop():
    full = sc.generate_keyholder_schemes(l_bits=L, **KW)
    pub = sc.derive_initiator_schemes(*full)
    enclave = _LocalEnclave(full)
    server = _LocalServer(pub, {1: 200, 2: 200})
    v1, _ = run_secure_compare(100, "00" * 32, 1, enclave=enclave, server=server)
    v2, _ = run_secure_compare(300, "00" * 32, 2, enclave=enclave, server=server)
    assert v1 == 1   # 100 <= 200
    assert v2 == 0   # 300 >  200


def test_drop_mid_comparison_raises_no_wrong_verdict():
    """A connection drop mid-comparison must propagate (so the host restarts the
    whole comparison), NEVER silently return a verdict -- a dropped secure compare
    must not become a false accept/reject."""
    import pytest
    full = sc.generate_keyholder_schemes(l_bits=L, **KW)
    pub = sc.derive_initiator_schemes(*full)

    class DroppingEnclave(_LocalEnclave):
        def compare_round(self, sid, batch):
            raise RuntimeError("enclave worker RPC failed (compare_round): connection drop")

    enc = DroppingEnclave(full)
    srv = _LocalServer(pub, {1: 200})
    with pytest.raises(RuntimeError):
        run_secure_compare(100, "00" * 32, 1, enclave=enc, server=srv)
