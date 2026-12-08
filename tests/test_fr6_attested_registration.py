"""Smoke tests for FR-6 Step 1 attested FIDO registration on VM 2.

Exercises the binding logic (sha256(pubkey_der) == report_data[:32])
and the MRENCLAVE pin check using fabricated quote-shaped byte
strings. No real DCAP quote / Intel chain required.
"""
from __future__ import annotations

import base64
import hashlib
import os

import pytest
from fastapi.testclient import TestClient


def _build_fake_quote(pubkey_der: bytes, mr_enclave_hex: str = "00" * 32) -> bytes:
    """Construct a 432-byte payload matching VM 2's quote parsing layout."""
    quote = bytearray(432)
    # mr_enclave at offset 112..144
    mre = bytes.fromhex(mr_enclave_hex)
    assert len(mre) == 32
    quote[112:144] = mre
    # report_data at offset 368..432: first 32 bytes = sha256(pubkey_der)
    rd = hashlib.sha256(pubkey_der).digest() + b"\x00" * 32
    quote[368:432] = rd
    return bytes(quote)


def _reload_fhe_remote_app():
    """Reload the module to pick up env var changes."""
    import importlib
    from src.fhe_remote import app as srv
    importlib.reload(srv)
    return srv


@pytest.fixture
def client(monkeypatch):
    # No pin by default.
    monkeypatch.delenv("BBMAS_PINNED_MRENCLAVE_HEX", raising=False)
    srv = _reload_fhe_remote_app()
    srv._fido_pubkeys.clear()
    return TestClient(srv.app)


def test_attested_register_accepts_correctly_bound_quote(client):
    pubkey = b"\x30\x81fakepubkey" + b"\x00" * 20  # nominal DER-ish bytes
    quote = _build_fake_quote(pubkey)
    r = client.post(
        "/fido/register-attested",
        json={
            "user_id": "alice",
            "pubkey_der_b64": base64.b64encode(pubkey).decode(),
            "quote_b64": base64.b64encode(quote).decode(),
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "registered_attested"
    assert body["user_id"] == "alice"
    assert body["pubkey_bytes"] == len(pubkey)
    assert body["mr_enclave_pinned"] is False


def test_attested_register_rejects_pubkey_hash_mismatch(client):
    pubkey = b"alice's real pubkey"
    other_pubkey = b"someone elses pubkey"
    # Build quote with HASH OF OTHER pubkey, but client sends Alice's.
    quote = _build_fake_quote(other_pubkey)
    r = client.post(
        "/fido/register-attested",
        json={
            "user_id": "alice",
            "pubkey_der_b64": base64.b64encode(pubkey).decode(),
            "quote_b64": base64.b64encode(quote).decode(),
        },
    )
    assert r.status_code == 400
    assert "report_data binding failed" in r.text


def test_attested_register_rejects_short_quote(client):
    pubkey = b"alice"
    short_quote = b"\x00" * 200
    r = client.post(
        "/fido/register-attested",
        json={
            "user_id": "alice",
            "pubkey_der_b64": base64.b64encode(pubkey).decode(),
            "quote_b64": base64.b64encode(short_quote).decode(),
        },
    )
    assert r.status_code == 400
    assert "quote too short" in r.text


def test_attested_register_enforces_mr_enclave_pin(monkeypatch):
    pin = "abcdef" + "00" * 29
    monkeypatch.setenv("BBMAS_PINNED_MRENCLAVE_HEX", pin)
    srv = _reload_fhe_remote_app()
    srv._fido_pubkeys.clear()
    cli = TestClient(srv.app)

    pubkey = b"alice pubkey"

    # Quote with WRONG mr_enclave -> rejected.
    wrong_quote = _build_fake_quote(pubkey, mr_enclave_hex="11" * 32)
    r = cli.post(
        "/fido/register-attested",
        json={
            "user_id": "alice",
            "pubkey_der_b64": base64.b64encode(pubkey).decode(),
            "quote_b64": base64.b64encode(wrong_quote).decode(),
        },
    )
    assert r.status_code == 403
    assert "pin mismatch" in r.text

    # Quote with correct mr_enclave -> accepted.
    good_quote = _build_fake_quote(pubkey, mr_enclave_hex=pin)
    r = cli.post(
        "/fido/register-attested",
        json={
            "user_id": "alice",
            "pubkey_der_b64": base64.b64encode(pubkey).decode(),
            "quote_b64": base64.b64encode(good_quote).decode(),
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["mr_enclave_pinned"] is True


# ---- attested /init binding -----------------------------
#
# When an MRENCLAVE pin is configured, /init must reject a key bundle
# that is not accompanied by a DCAP quote committing to the CKKS public
# key. These reject paths fail before the (expensive) crypto-context
# deserialize, so they need no real CKKS material -- a dummy cc/mult b64
# is enough to populate the required request fields.

_PK_BYTES = b"a stand-in for the serialized CKKS public key"


def _init_body(pk_bytes: bytes, quote: bytes | None):
    body = {
        "cc_b64": base64.b64encode(b"dummy-cc").decode(),
        "pk_b64": base64.b64encode(pk_bytes).decode(),
        "eval_mult_b64": base64.b64encode(b"dummy-mult").decode(),
    }
    if quote is not None:
        body["quote_b64"] = base64.b64encode(quote).decode()
    return body


@pytest.fixture
def pinned_client(monkeypatch):
    pin = "ab" * 32  # 32-byte mr_enclave = 64 hex chars
    monkeypatch.setenv("BBMAS_PINNED_MRENCLAVE_HEX", pin)
    srv = _reload_fhe_remote_app()
    return TestClient(srv.app), pin


def test_attested_init_rejects_missing_quote_when_pinned(pinned_client):
    client, _pin = pinned_client
    r = client.post("/init", json=_init_body(_PK_BYTES, quote=None))
    assert r.status_code == 400
    assert "attested /init required" in r.text


def test_attested_init_rejects_pk_binding_mismatch(pinned_client):
    client, pin = pinned_client
    # Quote commits to a DIFFERENT pk than the one in the bundle.
    quote = _build_fake_quote(b"some other pk", mr_enclave_hex=pin)
    r = client.post("/init", json=_init_body(_PK_BYTES, quote=quote))
    assert r.status_code == 400
    assert "report_data binding failed" in r.text


def test_attested_init_rejects_mr_enclave_mismatch(pinned_client):
    client, _pin = pinned_client
    # Correct pk binding, but the quote's mr_enclave is not the pin.
    quote = _build_fake_quote(_PK_BYTES, mr_enclave_hex="11" * 32)
    r = client.post("/init", json=_init_body(_PK_BYTES, quote=quote))
    assert r.status_code == 403
    assert "pin mismatch" in r.text
