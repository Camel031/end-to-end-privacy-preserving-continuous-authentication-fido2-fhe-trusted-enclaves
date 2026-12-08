"""WebAuthn registration + authentication ceremonies for the browser demo.

This module wires the four FastAPI endpoints that complement the Next.js
front end at ``web-next/``. The flow mirrors the standard FIDO2 passkey
ceremony:

  POST /webauthn/register/begin     -> PublicKeyCredentialCreationOptions
  POST /webauthn/register/complete  -> verify attestation, store credential
  POST /webauthn/login/begin        -> PublicKeyCredentialRequestOptions
  POST /webauthn/login/complete     -> verify assertion

In-memory storage (`_users`, `_challenges`) is module-scoped — sufficient
for the single-process demo. Restarts wipe registrations. A real
deployment would persist credentials in a database and use a shared
challenge store (e.g. Redis) so multiple replicas can validate.

This is distinct from ``src/fido/credential.py``: that module handles
the enclave-bound assertion that signs each authenticate verdict
(spec FR-6). WebAuthn here handles the browser-side ceremony — first
factor of the two-step login that gates access to the dashboard
before continuous behavioural auth takes over.
"""
from __future__ import annotations

import base64
import secrets
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from webauthn import (
    generate_authentication_options,
    generate_registration_options,
    options_to_json,
    verify_authentication_response,
    verify_registration_response,
)
from webauthn.helpers.cose import COSEAlgorithmIdentifier
from webauthn.helpers.structs import (
    AuthenticatorSelectionCriteria,
    PublicKeyCredentialDescriptor,
    ResidentKeyRequirement,
    UserVerificationRequirement,
)

# Relying-party identity. RP_ID must match the effective domain that
# serves the WebAuthn ceremony page. For the local demo Next.js runs
# on http://localhost:3000 and the API on http://localhost:8000, both
# share `localhost` as RP_ID. Production sets BBMAS_WEBAUTHN_RP_ID to
# the public hostname (e.g. "auth.example.com");
# the matching https origin is then accepted alongside the localhost
# dev origins.
import os as _os_rp


def _rp_identity() -> tuple[str, list[str]]:
    rp_id = _os_rp.environ.get("BBMAS_WEBAUTHN_RP_ID", "localhost")
    origins = [
        "http://localhost:3000",
        "http://localhost:8000",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8000",
    ]
    if rp_id != "localhost":
        origins.insert(0, f"https://{rp_id}")
    return rp_id, origins


RP_ID, EXPECTED_ORIGINS = _rp_identity()
RP_NAME = "FHE-FIDO-Bio Demo"


@dataclass
class StoredCredential:
    """One registered public-key credential for a user.

    Mirrors the subset of the WebAuthn PublicKeyCredentialDescriptor +
    AuthenticatorData fields we need to verify subsequent assertions.
    """

    credential_id: bytes
    public_key: bytes
    sign_count: int = 0
    transports: list[str] = field(default_factory=list)


# Per-username state. Both reset on uvicorn restart.
_users: dict[str, list[StoredCredential]] = {}
_register_challenges: dict[str, bytes] = {}
_login_challenges: dict[str, bytes] = {}


def _b64url_encode(data: bytes) -> str:
    """RFC4648 base64url without padding — the format the browser uses."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    """Inverse of _b64url_encode — re-add padding the spec strips."""
    padding = 4 - (len(data) % 4)
    if padding != 4:
        data = data + ("=" * padding)
    return base64.urlsafe_b64decode(data)


# ---------- request / response schemas ----------


class BeginRequest(BaseModel):
    username: str


class CompleteRegistrationRequest(BaseModel):
    username: str
    # The browser's PublicKeyCredential.toJSON() output. Schema is
    # untyped here because the webauthn library's structs accept
    # multiple shapes; we hand the dict straight to
    # verify_registration_response.
    response: dict[str, Any]


class CompleteAuthenticationRequest(BaseModel):
    username: str
    response: dict[str, Any]


# ---------- helpers ----------


def _get_user_credentials(username: str) -> list[StoredCredential]:
    if username not in _users:
        raise HTTPException(
            status_code=404, detail=f"user {username!r} has no registered credentials"
        )
    return _users[username]


def _ensure_username(username: str) -> None:
    if not username or len(username) > 128:
        raise HTTPException(status_code=400, detail="username invalid")


# ---------- router ----------


router = APIRouter(prefix="/webauthn", tags=["webauthn"])


@router.post("/register/begin")
def register_begin(req: BeginRequest) -> dict[str, Any]:
    """Issue a PublicKeyCredentialCreationOptions blob for the browser.

    The browser then calls ``navigator.credentials.create({publicKey: ...})``
    and POSTs the result to /webauthn/register/complete.
    """
    _ensure_username(req.username)

    # Stable per-username user.id so re-registration replaces rather
    # than creates a parallel credential. WebAuthn requires user.id to
    # be a byte sequence; we derive 16 bytes from the username's UTF-8
    # bytes padded/truncated. (Real deployments use a random UUID
    # stored next to the user record.)
    user_id_bytes = req.username.encode("utf-8")[:64].ljust(16, b"\x00")[:16]

    existing = [
        PublicKeyCredentialDescriptor(id=c.credential_id)
        for c in _users.get(req.username, [])
    ]

    options = generate_registration_options(
        rp_id=RP_ID,
        rp_name=RP_NAME,
        user_id=user_id_bytes,
        user_name=req.username,
        user_display_name=req.username,
        # Exclude already-registered credentials so the browser nudges
        # the user toward creating a fresh one if they retry.
        exclude_credentials=existing,
        authenticator_selection=AuthenticatorSelectionCriteria(
            resident_key=ResidentKeyRequirement.PREFERRED,
            user_verification=UserVerificationRequirement.PREFERRED,
        ),
        supported_pub_key_algs=[
            COSEAlgorithmIdentifier.ECDSA_SHA_256,
            COSEAlgorithmIdentifier.RSASSA_PKCS1_v1_5_SHA_256,
        ],
        # 32-byte challenge bound to this ceremony attempt; verified at
        # /complete to prevent replay.
        challenge=secrets.token_bytes(32),
    )

    _register_challenges[req.username] = options.challenge

    return {
        "publicKey": _options_to_dict(options_to_json(options)),
    }


@router.post("/register/complete")
def register_complete(req: CompleteRegistrationRequest) -> dict[str, Any]:
    """Verify the attestation and persist the credential."""
    _ensure_username(req.username)
    challenge = _register_challenges.pop(req.username, None)
    if challenge is None:
        raise HTTPException(
            status_code=400,
            detail="no active registration challenge for this username",
        )

    try:
        verification = verify_registration_response(
            credential=req.response,
            expected_challenge=challenge,
            expected_origin=EXPECTED_ORIGINS,
            expected_rp_id=RP_ID,
            require_user_verification=False,
        )
    except Exception as e:  # webauthn lib raises specific subclasses
        raise HTTPException(
            status_code=400, detail=f"attestation verification failed: {e}"
        )

    cred = StoredCredential(
        credential_id=verification.credential_id,
        public_key=verification.credential_public_key,
        sign_count=verification.sign_count,
        transports=_extract_transports(req.response),
    )
    _users.setdefault(req.username, [])
    # Replace any existing credential with the same id (re-registration).
    _users[req.username] = [
        c for c in _users[req.username] if c.credential_id != cred.credential_id
    ]
    _users[req.username].append(cred)

    return {
        "status": "ok",
        "credential_id": _b64url_encode(cred.credential_id),
        "username": req.username,
    }


@router.post("/login/begin")
def login_begin(req: BeginRequest) -> dict[str, Any]:
    """Issue PublicKeyCredentialRequestOptions for an authentication ceremony."""
    _ensure_username(req.username)
    creds = _get_user_credentials(req.username)

    options = generate_authentication_options(
        rp_id=RP_ID,
        allow_credentials=[
            PublicKeyCredentialDescriptor(id=c.credential_id) for c in creds
        ],
        user_verification=UserVerificationRequirement.PREFERRED,
        challenge=secrets.token_bytes(32),
    )

    _login_challenges[req.username] = options.challenge

    return {
        "publicKey": _options_to_dict(options_to_json(options)),
    }


@router.post("/login/complete")
def login_complete(req: CompleteAuthenticationRequest) -> dict[str, Any]:
    """Verify the assertion and bump the credential's sign_count."""
    _ensure_username(req.username)
    challenge = _login_challenges.pop(req.username, None)
    if challenge is None:
        raise HTTPException(
            status_code=400,
            detail="no active login challenge for this username",
        )

    creds = _get_user_credentials(req.username)

    # Match the credential the browser used by id.
    credential_id_b64 = req.response.get("id") or req.response.get("rawId")
    if credential_id_b64 is None:
        raise HTTPException(status_code=400, detail="response missing credential id")
    try:
        credential_id_bytes = _b64url_decode(credential_id_b64)
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"credential id is not valid base64url: {e}"
        )

    matching = next(
        (c for c in creds if c.credential_id == credential_id_bytes), None
    )
    if matching is None:
        raise HTTPException(
            status_code=400,
            detail="credential id does not match any registered credential",
        )

    try:
        verification = verify_authentication_response(
            credential=req.response,
            expected_challenge=challenge,
            expected_rp_id=RP_ID,
            expected_origin=EXPECTED_ORIGINS,
            credential_public_key=matching.public_key,
            credential_current_sign_count=matching.sign_count,
            require_user_verification=False,
        )
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"assertion verification failed: {e}"
        )

    matching.sign_count = verification.new_sign_count
    return {
        "status": "ok",
        "username": req.username,
        "credential_id": _b64url_encode(matching.credential_id),
        "new_sign_count": verification.new_sign_count,
    }


# ---------- internals ----------


def _options_to_dict(options_json: str) -> dict[str, Any]:
    """The library hands us serialized JSON. Wrap it back to a dict so
    FastAPI emits a single JSON document instead of an escaped string."""
    import json as _json
    return _json.loads(options_json)


def _extract_transports(response_json: dict[str, Any]) -> list[str]:
    """Pull the optional transports hint out of the attestation response."""
    return list(
        response_json.get("response", {}).get("transports", [])
        or response_json.get("transports", [])
        or []
    )


# Test helpers (only used by tests/test_webauthn.py — not by the
# running server). Exposed here rather than as private members of a
# fixture so tests in any directory can `from src.server.webauthn_routes
# import _reset_state`.


def _reset_state() -> None:
    _users.clear()
    _register_challenges.clear()
    _login_challenges.clear()


def _seed_user(username: str, credential: StoredCredential) -> None:
    _users.setdefault(username, []).append(credential)


def _set_login_challenge(username: str, challenge: bytes) -> None:
    _login_challenges[username] = challenge
