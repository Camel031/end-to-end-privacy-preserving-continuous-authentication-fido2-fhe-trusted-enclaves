"""Host-side mobile orchestration tests for EnclaveBackedRemoteFHEServer.

The four-modal (keystroke + accel) mobile path reuses the keystroke
machinery: fused embed + CKKS encrypt happen inside the enclave worker,
VM 2 stores the 256-d template and computes the masked distance, the
enclave judges in the masked domain. These tests mock the HTTP boundary
(requests) and the enclave client, mirroring test_enclave_backed_init.py,
so the orchestration can be asserted without a live VM 2 or SGX.

Key property under test: mobile templates live under a ``mobile::``
remote-id prefix on VM 2 so a user enrolled on both paths never has the
128-d keystroke template overwritten by the 256-d fused one (VM 2 keys
its registry by bare user_id).
"""
from __future__ import annotations

import base64
from typing import Any

import numpy as np
import pytest

_MOBILE_TAU = 0.358968171773016


class _FakeEnclaveClient:
    """Stub of the worker RPC client covering the mobile orchestration."""

    def __init__(self) -> None:
        self.fused_calls: list[tuple[np.ndarray, np.ndarray]] = []
        self.masked_calls: list[dict[str, Any]] = []
        self.fused_ct: bytes = b"F" * 1000
        self.masked_verdict: dict[str, Any] = {"passed": True}
        self.masked_signature: bytes = b"sig-bytes"

    # --- constructor dependencies (same as keystroke flow) ---

    def get_public_bundle(self) -> dict[str, bytes]:
        return {"cc": b"cc", "pk": b"pk-bytes", "mult": b"mult", "rot": b"rot"}

    def get_fido_pubkey(self) -> bytes:
        return b"fido-pub"

    def get_quote(self, bind_value: bytes = b"") -> tuple[bytes, bytes, float]:
        return b"report-data", b"quote-bytes", 1.0

    # --- mobile ops ---

    def fused_embed_and_encrypt(
        self, ks_features: np.ndarray, accel_features: np.ndarray,
    ) -> tuple[bytes, dict[str, Any]]:
        self.fused_calls.append((ks_features, accel_features))
        return self.fused_ct, {
            "status": "ok",
            "inference_ms": 1.0,
            "encrypt_ms": 2.0,
            "embedding_dim": 256,
            "embedding_l2": 1.0,
            "ct_len": len(self.fused_ct),
        }

    def decrypt_and_judge_masked(
        self,
        ct_dist_bytes: bytes,
        ct_threshold_bytes: bytes,
        nonce_hex: str | None = None,
    ) -> tuple[dict[str, Any], bytes]:
        self.masked_calls.append(
            {
                "ct_dist": ct_dist_bytes,
                "ct_threshold": ct_threshold_bytes,
                "nonce_hex": nonce_hex,
            }
        )
        return dict(self.masked_verdict), self.masked_signature


@pytest.fixture
def wired(monkeypatch):
    """Real EnclaveBackedRemoteFHEServer over a fake client + fake VM 2.

    Returns (server, fake_client, posts) where posts is the ordered list
    of (url, json_body) captured from requests.post. The /distance
    response is programmable via posts_router["distance"].
    """
    from src.fhe_remote import enclave_backed as eb

    posts: list[tuple[str, dict[str, Any]]] = []
    router: dict[str, dict[str, Any]] = {
        "distance": {
            "ct_b64": base64.b64encode(b"D" * 700).decode(),
            "compute_ms": 3.0,
            "ct_threshold_b64": base64.b64encode(b"T" * 1000).decode(),
            "noise_injection": True,
        }
    }

    class _Resp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._body = body

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return self._body

    def fake_post(url, json=None, timeout=None):  # noqa: A002
        posts.append((url, json))
        if url.endswith("/distance"):
            return _Resp(dict(router["distance"]))
        return _Resp({"noise_injection_enabled": True})

    def fake_get(url, timeout=None):
        return _Resp({"users": []})

    monkeypatch.setattr(eb.requests, "post", fake_post)
    monkeypatch.setattr(eb.requests, "get", fake_get)

    client = _FakeEnclaveClient()
    server = eb.EnclaveBackedRemoteFHEServer(client, "http://vm2:8001")
    posts.clear()  # drop the /init traffic; tests assert per-call traffic
    return server, client, posts, router


def _features() -> tuple[list[list[float]], list[list[float]]]:
    ks = np.random.default_rng(0).random((20, 5)).astype(np.float32)
    accel = np.random.default_rng(1).random((30, 4)).astype(np.float32)
    return ks, accel


def test_enroll_mobile_pushes_prefixed_template_and_threshold(wired) -> None:
    server, client, posts, _router = wired
    ks, accel = _features()

    result = server.enroll_mobile(
        "alice", ks, accel, threshold_squared=_MOBILE_TAU**2,
    )

    enroll_posts = [(u, b) for u, b in posts if u.endswith("/enroll")]
    assert len(enroll_posts) == 1
    url, body = enroll_posts[0]
    assert body["user_id"] == "mobile::alice"
    assert base64.b64decode(body["ct_b64"]) == client.fused_ct

    threshold_posts = [(u, b) for u, b in posts if "/thresholds/" in u]
    assert len(threshold_posts) == 1
    t_url, t_body = threshold_posts[0]
    assert t_url.endswith("/thresholds/mobile::alice")
    assert t_body["threshold_squared"] == pytest.approx(_MOBILE_TAU**2)

    # FIDO pubkey registered for the prefixed remote id (attested path
    # preferred; either register endpoint must carry the prefixed id).
    fido_posts = [b for u, b in posts if "/fido/register" in u]
    assert fido_posts and all(b["user_id"] == "mobile::alice" for b in fido_posts)

    assert server.templates.get("mobile::alice") is True
    assert server.is_mobile_enrolled("alice")
    assert not server.is_mobile_enrolled("bob")
    assert result["remote_user_id"] == "mobile::alice"
    assert result["ct_bytes"] == len(client.fused_ct)


def test_authenticate_mobile_uses_masked_judge_with_nonce(wired) -> None:
    server, client, posts, _router = wired
    ks, accel = _features()
    server.templates["mobile::alice"] = True

    result = server.authenticate_mobile(
        "alice", ks, accel, nonce_hex="ab" * 32,
    )

    dist_posts = [(u, b) for u, b in posts if u.endswith("/distance")]
    assert len(dist_posts) == 1
    assert dist_posts[0][1]["user_id"] == "mobile::alice"

    assert len(client.masked_calls) == 1
    call = client.masked_calls[0]
    assert call["ct_dist"] == b"D" * 700
    assert call["ct_threshold"] == b"T" * 1000
    assert call["nonce_hex"] == "ab" * 32

    assert result["verdict"]["passed"] is True
    assert result["signature"] == b"sig-bytes"
    assert result["ct_dist_bytes"] == b"D" * 700
    assert result["ct_live_bytes"] == client.fused_ct
    assert result["remote_user_id"] == "mobile::alice"


def test_authenticate_mobile_requires_masked_threshold(wired) -> None:
    """Without VM 2 noise injection the enclave would fall back to its
    internal keystroke threshold, which is wrong for the mobile operating
    point -- the orchestration must refuse instead."""
    server, _client, _posts, router = wired
    ks, accel = _features()
    server.templates["mobile::alice"] = True
    router["distance"] = {
        "ct_b64": base64.b64encode(b"D" * 700).decode(),
        "compute_ms": 3.0,
    }

    with pytest.raises(RuntimeError, match="masked"):
        server.authenticate_mobile("alice", ks, accel)


def test_authenticate_mobile_unknown_user_raises(wired) -> None:
    server, _client, _posts, _router = wired
    ks, accel = _features()

    with pytest.raises(KeyError):
        server.authenticate_mobile("nobody", ks, accel)
