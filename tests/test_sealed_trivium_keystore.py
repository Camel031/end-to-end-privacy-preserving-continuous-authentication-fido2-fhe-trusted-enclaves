"""M3 Phase-C: sealed per-user Trivium key store + durable monotonic IV."""

from __future__ import annotations

import pytest

from src.transcipher.sealed_key_store import (
    check_and_advance_iv,
    generate_and_seal_key,
    load_sealed_key,
)
from src.transcipher.trivium import TRIVIUM_IV_BYTES, TRIVIUM_KEY_BYTES


def test_generate_seal_then_load_roundtrips(tmp_path):
    key = generate_and_seal_key(tmp_path, "alice")
    assert len(key) == TRIVIUM_KEY_BYTES
    assert load_sealed_key(tmp_path, "alice") == key


def test_unprovisioned_user_loads_none(tmp_path):
    assert load_sealed_key(tmp_path, "nobody") is None


def test_keys_are_per_user_and_random(tmp_path):
    a = generate_and_seal_key(tmp_path, "alice")
    b = generate_and_seal_key(tmp_path, "bob")
    assert a != b
    assert load_sealed_key(tmp_path, "alice") == a
    assert load_sealed_key(tmp_path, "bob") == b


def test_mobile_remote_id_is_a_safe_filename(tmp_path):
    # the mobile path keys on "mobile::<uid>" -- must not break the path
    key = generate_and_seal_key(tmp_path, "mobile::sc_mobile")
    assert load_sealed_key(tmp_path, "mobile::sc_mobile") == key


def test_iv_must_strictly_advance(tmp_path):
    generate_and_seal_key(tmp_path, "alice")
    iv1 = (1).to_bytes(TRIVIUM_IV_BYTES, "big")
    iv2 = (2).to_bytes(TRIVIUM_IV_BYTES, "big")
    check_and_advance_iv(tmp_path, "alice", iv1)
    check_and_advance_iv(tmp_path, "alice", iv2)
    # replay of iv2 rejected
    with pytest.raises(ValueError):
        check_and_advance_iv(tmp_path, "alice", iv2)
    # a lower IV rejected
    with pytest.raises(ValueError):
        check_and_advance_iv(tmp_path, "alice", iv1)


def test_iv_highwater_is_durable_across_calls(tmp_path):
    generate_and_seal_key(tmp_path, "alice")
    check_and_advance_iv(tmp_path, "alice", (5).to_bytes(TRIVIUM_IV_BYTES, "big"))
    # a fresh call (simulating a worker restart -- state read from disk)
    with pytest.raises(ValueError):
        check_and_advance_iv(tmp_path, "alice", (5).to_bytes(TRIVIUM_IV_BYTES, "big"))
    check_and_advance_iv(tmp_path, "alice", (6).to_bytes(TRIVIUM_IV_BYTES, "big"))


def test_regenerating_key_resets_iv(tmp_path):
    generate_and_seal_key(tmp_path, "alice")
    check_and_advance_iv(tmp_path, "alice", (9).to_bytes(TRIVIUM_IV_BYTES, "big"))
    # re-enrollment mints a fresh key and resets the IV high-water mark to 0,
    # so a low IV is valid again under the NEW key
    generate_and_seal_key(tmp_path, "alice")
    check_and_advance_iv(tmp_path, "alice", (1).to_bytes(TRIVIUM_IV_BYTES, "big"))


def test_iv_wrong_size_rejected(tmp_path):
    generate_and_seal_key(tmp_path, "alice")
    with pytest.raises(ValueError):
        check_and_advance_iv(tmp_path, "alice", b"\x01\x02")
