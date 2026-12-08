"""S5: the FIDO2 assertion must bind to the user, not just the enclave.

All users on a VM share one enclave-bound signing key, and the signed tuple
(verdict || nonce || sha256(ct_dist)) carried no user_id, so an untrusted host
could replay user A's pass-assertion into user B's session. The assertion now
binds user_id, so a signature issued for one user is rejected under another.
"""
from __future__ import annotations

import os

from src.fido.credential import FidoCredential, verify_assertion


def _common():
    return {
        "verdict": True,
        "nonce": os.urandom(32),
        "ct_dist_bytes": b"ciphertext-distance-blob",
    }


def test_signature_verifies_for_the_same_user():
    cred = FidoCredential.generate()
    c = _common()
    sig = cred.sign_assertion(user_id="alice", **c)
    assert verify_assertion(
        cred.public_der(), user_id="alice", signature_der=sig, **c
    ) is True


def test_signature_rejected_under_a_different_user():
    cred = FidoCredential.generate()
    c = _common()
    sig = cred.sign_assertion(user_id="alice", **c)
    # Same enclave key, same verdict/nonce/ct -- only the bound user differs.
    assert verify_assertion(
        cred.public_der(), user_id="bob", signature_der=sig, **c
    ) is False


def test_tampered_verdict_still_rejected():
    cred = FidoCredential.generate()
    c = _common()
    sig = cred.sign_assertion(user_id="alice", **c)
    flipped = dict(c, verdict=False)
    assert verify_assertion(
        cred.public_der(), user_id="alice", signature_der=sig, **flipped
    ) is False
