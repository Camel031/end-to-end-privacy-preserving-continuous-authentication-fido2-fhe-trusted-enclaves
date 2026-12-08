"""VM 1 client wiring tests for EnclaveBackedRemoteFHEServer.

These mock the HTTP boundary (requests) and the enclave client so the
/init payload construction can be asserted without a live VM 2 or a
real SGX enclave.
"""
from __future__ import annotations

import base64
from typing import Any

import pytest


class _FakeEnclaveClient:
    def __init__(self) -> None:
        self.quote_bind: bytes | None = None

    def get_public_bundle(self) -> dict[str, bytes]:
        return {"cc": b"cc", "pk": b"pk-bytes", "mult": b"mult", "rot": b"rot"}

    def get_fido_pubkey(self) -> bytes:
        return b"fido-pub"

    def get_quote(self, bind_value: bytes = b"") -> tuple[bytes, bytes, float]:
        self.quote_bind = bind_value
        return b"report-data", b"quote-bytes", 1.0


@pytest.fixture
def captured(monkeypatch):
    """Patch module-level requests; capture the /init JSON body."""
    from src.fhe_remote import enclave_backed as eb

    box: dict[str, Any] = {}

    class _Resp:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return {"noise_injection_enabled": False, "users": []}

    def fake_post(url, json=None, timeout=None):  # noqa: A002
        if url.endswith("/init"):
            box["init"] = json
        return _Resp()

    def fake_get(url, timeout=None):
        return _Resp()

    monkeypatch.setattr(eb.requests, "post", fake_post)
    monkeypatch.setattr(eb.requests, "get", fake_get)
    return eb, box


def test_init_payload_carries_embedding_dim(captured):
    eb, box = captured
    eb.EnclaveBackedRemoteFHEServer(
        _FakeEnclaveClient(), "http://vm2:8001", embedding_dim=256
    )
    assert box["init"]["embedding_dim"] == 256


def test_init_payload_defaults_embedding_dim_to_128(captured):
    eb, box = captured
    eb.EnclaveBackedRemoteFHEServer(_FakeEnclaveClient(), "http://vm2:8001")
    assert box["init"]["embedding_dim"] == 128


def test_init_payload_carries_pk_bound_quote(captured):
    """/init carries a DCAP quote bound to the CKKS public key."""
    eb, box = captured
    fake = _FakeEnclaveClient()
    eb.EnclaveBackedRemoteFHEServer(fake, "http://vm2:8001")
    assert box["init"]["quote_b64"] == base64.b64encode(b"quote-bytes").decode()
    # The quote must commit to the exact pk bytes sent as pk_b64.
    assert fake.quote_bind == b"pk-bytes"


# ---- ciphertext size sanity check on the VM 2 -> enclave path ----


def _build_server(monkeypatch):
    from src.fhe_remote import enclave_backed as eb

    class _Resp:
        def raise_for_status(self) -> None:
            pass

        def json(self):
            return {"noise_injection_enabled": False, "users": []}

    monkeypatch.setattr(eb.requests, "post", lambda *a, **k: _Resp())
    monkeypatch.setattr(eb.requests, "get", lambda *a, **k: _Resp())
    srv = eb.EnclaveBackedRemoteFHEServer(_FakeEnclaveClient(), "http://vm2:8001")
    srv.templates["u"] = True
    return eb, srv


def _patch_distance_response(monkeypatch, eb, *, ct_bytes, threshold_bytes=None):
    body = {
        "ct_b64": base64.b64encode(ct_bytes).decode(),
        "compute_ms": 1.0,
    }
    if threshold_bytes is not None:
        body["ct_threshold_b64"] = base64.b64encode(threshold_bytes).decode()

    class _R:
        def raise_for_status(self) -> None:
            pass

        def json(self):
            return body

    monkeypatch.setattr(eb.requests, "post", lambda *a, **k: _R())


def test_compute_distance_rejects_undersized_ciphertext(monkeypatch):
    """A malicious / broken VM 2 returning a few bytes of garbage must be
    rejected before the enclave tries to deserialize it."""
    eb, srv = _build_server(monkeypatch)
    _patch_distance_response(monkeypatch, eb, ct_bytes=b"\x00" * 16)
    sent = b"A" * 1_000_000  # ~1 MiB live ciphertext
    with pytest.raises(ValueError, match="ciphertext"):
        srv.compute_distance_bytes("u", sent)


def test_compute_distance_rejects_oversized_ciphertext(monkeypatch):
    """An absurdly large payload (DoS / corruption) is rejected too."""
    eb, srv = _build_server(monkeypatch)
    sent = b"A" * 1_000_000
    _patch_distance_response(monkeypatch, eb, ct_bytes=b"\x00" * (4 * len(sent)))
    with pytest.raises(ValueError, match="ciphertext"):
        srv.compute_distance_bytes("u", sent)


def test_compute_distance_accepts_plausible_ciphertext(monkeypatch):
    """A returned ciphertext within the size envelope of the sent one is
    accepted (dist ct is at a lower level so it can be smaller)."""
    eb, srv = _build_server(monkeypatch)
    sent = b"A" * 1_000_000
    dist = b"\x01" * 700_000          # ~0.7x, a real depth-reduced dist ct
    tau = b"\x02" * 1_000_000         # fresh masked threshold ct
    _patch_distance_response(monkeypatch, eb, ct_bytes=dist, threshold_bytes=tau)
    out_dist, out_tau = srv.compute_distance_bytes("u", sent)
    assert out_dist == dist
    assert out_tau == tau


def test_compute_distance_threads_unmask_into_vm2_body(monkeypatch):
    eb, srv = _build_server(monkeypatch)
    captured = {}

    class _R:
        def raise_for_status(self): pass
        def json(self):
            return {"ct_b64": base64.b64encode(b"\x01" * 700_000).decode(),
                    "compute_ms": 1.0}

    def fake_post(url, json=None, timeout=None):  # noqa: A002
        captured["body"] = json
        return _R()

    monkeypatch.setattr(eb.requests, "post", fake_post)
    srv.compute_distance_bytes("u", b"A" * 1_000_000, unmask=True)
    assert captured["body"]["unmask"] is True
