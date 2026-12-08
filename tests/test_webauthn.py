"""Smoke tests for the WebAuthn registration + authentication endpoints.

Browser-side ceremonies normally require a real authenticator (Touch ID,
YubiKey, etc.) to produce attestation/assertion blobs. For server-side
tests we mock the two verification functions from the ``webauthn``
library so we only validate the FastAPI wiring (challenge issue,
response routing, credential storage, error paths) and not the COSE/
ASN.1 crypto — the library has its own test suite for that.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.server import webauthn_routes
from src.server.webauthn_routes import StoredCredential, _reset_state


# Standalone FastAPI app so we don't need the heavy startup hook from
# src.server.app (which spins up ONNX + CKKS + enclave client). Just the
# webauthn router under test.
from fastapi import FastAPI


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(webauthn_routes.router)
    _reset_state()
    return TestClient(app)


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


@dataclass
class _FakeRegVerification:
    credential_id: bytes
    credential_public_key: bytes
    sign_count: int = 0


@dataclass
class _FakeAuthVerification:
    new_sign_count: int


def test_register_begin_returns_creation_options(client: TestClient) -> None:
    resp = client.post(
        "/webauthn/register/begin", json={"username": "alice"}
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "publicKey" in body
    pk = body["publicKey"]
    # Sanity check the WebAuthn CreationOptions skeleton.
    assert pk["rp"]["id"] == "localhost"
    assert pk["rp"]["name"] == "FHE-FIDO-Bio Demo"
    assert pk["user"]["name"] == "alice"
    assert "challenge" in pk
    assert isinstance(pk["challenge"], str) and len(pk["challenge"]) > 16
    # Server must have remembered the challenge so /complete can verify it.
    assert "alice" in webauthn_routes._register_challenges


def test_register_complete_stores_credential(client: TestClient) -> None:
    # First /begin to seed the challenge.
    client.post("/webauthn/register/begin", json={"username": "bob"})
    fake_cred_id = b"\x01" * 32
    fake_pubkey = b"\x02" * 65  # placeholder COSE EC2 key bytes

    with patch(
        "src.server.webauthn_routes.verify_registration_response",
        return_value=_FakeRegVerification(
            credential_id=fake_cred_id,
            credential_public_key=fake_pubkey,
            sign_count=0,
        ),
    ):
        resp = client.post(
            "/webauthn/register/complete",
            json={
                "username": "bob",
                "response": {
                    "id": _b64url(fake_cred_id),
                    "rawId": _b64url(fake_cred_id),
                    "response": {
                        "clientDataJSON": "irrelevant-because-mocked",
                        "attestationObject": "irrelevant-because-mocked",
                        "transports": ["internal"],
                    },
                    "type": "public-key",
                },
            },
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "ok"
    assert body["username"] == "bob"
    assert body["credential_id"] == _b64url(fake_cred_id)
    # Credential persisted in module state for the next login.
    stored = webauthn_routes._users["bob"]
    assert len(stored) == 1
    assert stored[0].credential_id == fake_cred_id
    assert stored[0].public_key == fake_pubkey
    # And the one-shot challenge was consumed.
    assert "bob" not in webauthn_routes._register_challenges


def test_login_begin_lists_registered_credentials(client: TestClient) -> None:
    cred_id = b"\x42" * 32
    webauthn_routes._seed_user(
        "carol",
        StoredCredential(credential_id=cred_id, public_key=b"\x03" * 65, sign_count=0),
    )
    resp = client.post("/webauthn/login/begin", json={"username": "carol"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    pk = body["publicKey"]
    assert pk["rpId"] == "localhost"
    assert "challenge" in pk
    # The credential we seeded should appear in allowCredentials.
    allow = pk.get("allowCredentials") or []
    assert any(c.get("id") == _b64url(cred_id) for c in allow), pk


def test_login_complete_verifies_assertion(client: TestClient) -> None:
    cred_id = b"\x55" * 32
    webauthn_routes._seed_user(
        "dave",
        StoredCredential(credential_id=cred_id, public_key=b"\x04" * 65, sign_count=7),
    )
    # Inject a known active challenge so /complete has something to verify.
    webauthn_routes._set_login_challenge("dave", b"\x09" * 32)

    with patch(
        "src.server.webauthn_routes.verify_authentication_response",
        return_value=_FakeAuthVerification(new_sign_count=8),
    ):
        resp = client.post(
            "/webauthn/login/complete",
            json={
                "username": "dave",
                "response": {
                    "id": _b64url(cred_id),
                    "rawId": _b64url(cred_id),
                    "response": {
                        "clientDataJSON": "irrelevant-because-mocked",
                        "authenticatorData": "irrelevant-because-mocked",
                        "signature": "irrelevant-because-mocked",
                        "userHandle": "",
                    },
                    "type": "public-key",
                },
            },
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "ok"
    assert body["new_sign_count"] == 8
    # Sign counter was advanced in the stored credential.
    assert webauthn_routes._users["dave"][0].sign_count == 8


def test_login_complete_rejects_unknown_credential(client: TestClient) -> None:
    webauthn_routes._seed_user(
        "eve",
        StoredCredential(credential_id=b"\xAA" * 32, public_key=b"\x05" * 65),
    )
    webauthn_routes._set_login_challenge("eve", b"\x10" * 32)

    resp = client.post(
        "/webauthn/login/complete",
        json={
            "username": "eve",
            "response": {
                "id": _b64url(b"\xFF" * 32),  # different from the seeded cred
                "rawId": _b64url(b"\xFF" * 32),
                "response": {
                    "clientDataJSON": "x", "authenticatorData": "x",
                    "signature": "x", "userHandle": "",
                },
                "type": "public-key",
            },
        },
    )
    assert resp.status_code == 400
    assert "credential id" in resp.json()["detail"].lower()


def test_login_begin_for_unknown_user_404(client: TestClient) -> None:
    resp = client.post("/webauthn/login/begin", json={"username": "ghost"})
    assert resp.status_code == 404


# ---- RP identity must be deployable to a public hostname ----

def test_rp_identity_defaults_to_localhost(monkeypatch) -> None:
    monkeypatch.delenv("BBMAS_WEBAUTHN_RP_ID", raising=False)
    rp_id, origins = webauthn_routes._rp_identity()
    assert rp_id == "localhost"
    assert "http://localhost:3000" in origins


def test_rp_identity_configurable_via_env(monkeypatch) -> None:
    """Production sets BBMAS_WEBAUTHN_RP_ID to the public hostname; the
    https origin for that hostname must be accepted while the localhost
    dev origins keep working."""
    monkeypatch.setenv("BBMAS_WEBAUTHN_RP_ID", "demo.example.org")
    rp_id, origins = webauthn_routes._rp_identity()
    assert rp_id == "demo.example.org"
    assert "https://demo.example.org" in origins
    assert "http://localhost:3000" in origins
