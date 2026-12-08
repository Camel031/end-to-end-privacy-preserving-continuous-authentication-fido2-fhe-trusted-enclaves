"""M3 Phase-C: ECIES wrapping of the per-user Trivium key to its client."""

from __future__ import annotations

import os

import pytest

from src.transcipher.key_exchange import (
    generate_client_keypair,
    unwrap_key,
    wrap_key_for_client,
)
from src.transcipher.trivium import TRIVIUM_KEY_BYTES


def test_wrap_then_unwrap_roundtrips_the_key():
    priv, pub_der = generate_client_keypair()
    key = os.urandom(TRIVIUM_KEY_BYTES)
    blob = wrap_key_for_client(pub_der, key)
    recovered = unwrap_key(
        priv, blob["enclave_eph_pubkey_der"], blob["nonce"], blob["wrapped"]
    )
    assert recovered == key


def test_wrapped_blob_is_not_the_plaintext_key():
    _, pub_der = generate_client_keypair()
    key = os.urandom(TRIVIUM_KEY_BYTES)
    blob = wrap_key_for_client(pub_der, key)
    assert key not in blob["wrapped"]
    assert len(blob["wrapped"]) > TRIVIUM_KEY_BYTES  # GCM tag appended


def test_wrong_client_key_cannot_unwrap():
    _, pub_der = generate_client_keypair()
    wrong_priv, _ = generate_client_keypair()
    key = os.urandom(TRIVIUM_KEY_BYTES)
    blob = wrap_key_for_client(pub_der, key)
    with pytest.raises(Exception):
        unwrap_key(
            wrong_priv, blob["enclave_eph_pubkey_der"], blob["nonce"], blob["wrapped"]
        )


def test_each_wrap_uses_a_fresh_ephemeral_and_nonce():
    _, pub_der = generate_client_keypair()
    key = os.urandom(TRIVIUM_KEY_BYTES)
    b1 = wrap_key_for_client(pub_der, key)
    b2 = wrap_key_for_client(pub_der, key)
    assert b1["enclave_eph_pubkey_der"] != b2["enclave_eph_pubkey_der"]
    assert b1["nonce"] != b2["nonce"]
    assert b1["wrapped"] != b2["wrapped"]
