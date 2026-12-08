"""Endpoint tests for the mobile path routed through the enclave worker.

When the enclave worker serves the fused four-modal encoder
(worker health reports mobile_enabled), /enroll/mobile and
/authenticate/mobile must go through the in-enclave fused embed +
CKKS encrypt, the VM 2 masked distance, and the in-enclave masked
judge -- never the plaintext host engine. The response then carries a
``protected`` flag and masked values instead of plaintext distances
(NFR-6 for the mobile path).

The enclave client and VM 2 are faked at the same boundaries as
tests/test_enclave_backed_mobile.py; the EnclaveBackedRemoteFHEServer
in the middle is real.
"""
from __future__ import annotations

import base64
from typing import Any, Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

_MOBILE_TAU = 0.358968171773016


class _FakeEnclaveClient:
    def __init__(self) -> None:
        self.fused_ct: bytes = b"F" * 1000
        self.masked_verdict: dict[str, Any] = {"passed": True}

    def get_public_bundle(self) -> dict[str, bytes]:
        return {"cc": b"cc", "pk": b"pk-bytes", "mult": b"mult", "rot": b"rot"}

    def get_fido_pubkey(self) -> bytes:
        return b"fido-pub"

    def get_quote(self, bind_value: bytes = b"") -> tuple[bytes, bytes, float]:
        return b"report-data", b"quote-bytes", 1.0

    def fused_embed_and_encrypt(
        self, ks_features: np.ndarray, accel_features: np.ndarray,
    ) -> tuple[bytes, dict[str, Any]]:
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
        return dict(self.masked_verdict), b"sig-bytes"


@pytest.fixture
def enclave_app(monkeypatch) -> Iterator[tuple[TestClient, dict[str, Any]]]:
    """App wired to a fake enclave client + fake VM 2, mobile-in-enclave on."""
    from src.fhe_remote import enclave_backed as eb
    from src.server import app as server_module

    posts: list[tuple[str, dict[str, Any]]] = []
    router: dict[str, dict[str, Any]] = {
        "distance": {
            "ct_b64": base64.b64encode(b"D" * 700).decode(),
            "compute_ms": 3.0,
            "ct_threshold_b64": base64.b64encode(b"T" * 1000).decode(),
            "noise_injection": True,
        },
        "fido_verify": {"accepted": True},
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
        if url.endswith("/fido/verify"):
            return _Resp(dict(router["fido_verify"]))
        return _Resp({"noise_injection_enabled": True})

    def fake_get(url, timeout=None):
        return _Resp({"users": []})

    monkeypatch.setattr(eb.requests, "post", fake_post)
    monkeypatch.setattr(eb.requests, "get", fake_get)

    fake_client = _FakeEnclaveClient()
    server = eb.EnclaveBackedRemoteFHEServer(fake_client, "http://vm2:8001")

    saved = {
        name: getattr(server_module, name)
        for name in (
            "_engine", "_server", "_judge", "_enclave_client",
            "_mobile_engine", "_mobile_in_enclave",
        )
    }
    server_module._engine = None
    server_module._judge = None
    server_module._server = server
    server_module._enclave_client = fake_client
    server_module._mobile_engine = None
    server_module._mobile_in_enclave = True
    server_module._trust.clear()
    server_module._challenges.clear()
    posts.clear()

    ctx = {
        "posts": posts,
        "router": router,
        "fake_client": fake_client,
        "server": server,
        "module": server_module,
    }
    try:
        yield TestClient(server_module.app), ctx
    finally:
        for name, value in saved.items():
            setattr(server_module, name, value)
        server_module._trust.clear()
        server_module._challenges.clear()


def _payload(user_id: str = "alice") -> dict[str, Any]:
    rng = np.random.default_rng(0)
    ks = rng.random((20, 5))
    # Varied integer key ids + jittered timing so the enrollment-quality
    # gate (distinct keys, timing variance) accepts the synthetic sample.
    ks[:, 4] = [ord(c) for c in "thequickbrownfoxjumps"[:20]]
    return {
        "user_id": user_id,
        "keystroke_features": ks.tolist(),
        "accel_features": rng.random((30, 4)).tolist(),
    }


def test_enroll_mobile_routes_through_enclave(enclave_app) -> None:
    client, ctx = enclave_app
    resp = client.post("/enroll/mobile", json=_payload())
    assert resp.status_code == 201
    body = resp.json()
    assert body["status"] == "enrolled"
    assert body["user_id"] == "alice"
    assert body["protected"] is True
    assert body["fused_embedding_dim"] == 256
    assert body["ciphertext_bytes"] == 1000
    assert body["n_enrol_samples"] == 1

    enroll_posts = [b for u, b in ctx["posts"] if u.endswith("/enroll")]
    assert enroll_posts and enroll_posts[0]["user_id"] == "mobile::alice"
    threshold_posts = [
        (u, b) for u, b in ctx["posts"] if "/thresholds/" in u
    ]
    assert threshold_posts
    assert threshold_posts[0][0].endswith("/thresholds/mobile::alice")
    assert threshold_posts[0][1]["threshold_squared"] == pytest.approx(
        _MOBILE_TAU**2
    )

    health = client.get("/health").json()
    assert health["mobile_enabled"] is True
    assert health["mobile"]["protected"] is True
    assert health["mobile"]["n_enrolled"] == 1


def test_authenticate_mobile_protected_no_plaintext_distances(enclave_app) -> None:
    client, _ctx = enclave_app
    client.post("/enroll/mobile", json=_payload())

    resp = client.post("/authenticate/mobile", json=_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert body["verdict"] is True
    assert body["protected"] is True
    # NFR-6: the host process never sees plaintext fused/per-modality
    # distances on the enclave path.
    assert body["score"] is None
    assert body["threshold"] is None
    assert body["ks_distance"] is None
    assert body["accel_distance"] is None
    assert "masked_distance" not in body or body["masked_distance"] is None
    assert "masked_threshold" not in body or body["masked_threshold"] is None
    assert body["timings"]["total_ms"] >= 0.0


def test_authenticate_mobile_fido_downgrade(enclave_app) -> None:
    """A failed RP-side signature check downgrades the verdict."""
    client, ctx = enclave_app
    client.post("/enroll/mobile", json=_payload())

    nonce_hex = client.get("/challenge").json()["nonce_hex"]
    ctx["router"]["fido_verify"] = {"accepted": False}
    payload = {**_payload(), "nonce_hex": nonce_hex}
    resp = client.post("/authenticate/mobile", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["fido_accepted"] is False
    assert body["verdict"] is False


def test_authenticate_mobile_rejects_bad_nonce(enclave_app) -> None:
    client, _ctx = enclave_app
    client.post("/enroll/mobile", json=_payload())

    payload = {**_payload(), "nonce_hex": "00" * 32}
    resp = client.post("/authenticate/mobile", json=payload)
    assert resp.status_code == 401


def test_authenticate_mobile_unenrolled_404(enclave_app) -> None:
    client, _ctx = enclave_app
    resp = client.post("/authenticate/mobile", json=_payload("ghost"))
    assert resp.status_code == 404


def test_mobile_falls_back_to_plaintext_engine_without_enclave() -> None:
    """Without the enclave worker the legacy host-process path still works
    and is explicitly marked unprotected."""
    from src.server import app as server_module

    class _StubMobileEngine:
        threshold = _MOBILE_TAU
        modalities = ["keystroke", "accel"]
        keystroke_weight = 0.7
        accel_weight = 0.3

        def enrolled_users(self) -> list[str]:
            return ["alice"]

        def enroll(self, user_id: str, features: Any) -> dict[str, Any]:
            return {
                "status": "enrolled",
                "user_id": user_id,
                "n_enrol_samples": 1,
                "fused_embedding_dim": 256,
                "ks_embedding_dim": 128,
                "accel_embedding_dim": 128,
            }

        def authenticate(self, user_id: str, features: Any) -> dict[str, Any]:
            return {
                "verdict": True,
                "score": 0.21,
                "threshold": _MOBILE_TAU,
                "ks_distance": 0.2,
                "accel_distance": 0.3,
                "ks_weight": 0.7,
                "accel_weight": 0.3,
                "user_id": user_id,
            }

    saved = {
        name: getattr(server_module, name)
        for name in ("_enclave_client", "_mobile_engine", "_mobile_in_enclave")
    }
    server_module._enclave_client = None
    server_module._mobile_in_enclave = False
    server_module._mobile_engine = _StubMobileEngine()
    server_module._trust.clear()
    try:
        client = TestClient(server_module.app)
        resp = client.post("/enroll/mobile", json=_payload())
        assert resp.status_code == 201
        assert resp.json()["protected"] is False

        resp = client.post("/authenticate/mobile", json=_payload())
        assert resp.status_code == 200
        body = resp.json()
        assert body["protected"] is False
        assert body["score"] == pytest.approx(0.21)
        assert body["ks_distance"] == pytest.approx(0.2)
    finally:
        for name, value in saved.items():
            setattr(server_module, name, value)
        server_module._trust.clear()
