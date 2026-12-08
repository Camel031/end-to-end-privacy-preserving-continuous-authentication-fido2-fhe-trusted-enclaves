"""Untrusted FHE compute service (VM 2).

This is the "server" half of the three-tier FHE-FIDO-Bio architecture.
It runs on a regular Azure VM with no SGX, receives a CKKS crypto
context plus the public key and eval keys from the trusted authenticator
(VM 1), and computes ciphertext distance² operations against an
in-memory registry of encrypted templates.

It NEVER receives or holds the secret key. A complete compromise of
this process reveals only ciphertext — the biometric template stays
encrypted under CKKS, unreadable without the secret key sealed inside
the SGX enclave on VM 1.

Endpoints:
    GET  /health                       liveness + registry size
    GET  /users                        list enrolled user IDs
    POST /init                         receive cc + pk + eval keys
                                       (clears any existing templates --
                                        new keys make old ciphertexts
                                        un-decryptable)
    POST /enroll                       store encrypted template
    DELETE /templates/{user_id}        forget one user
    POST /reset                        forget every user
    POST /distance                     compute encrypted distance² against
                                       a stored template

All ciphertext payloads are base64-encoded openfhe BINARY blobs.
"""
from __future__ import annotations

import base64
import secrets
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import openfhe

from src.fhe import secure_compare as sc
from src.fhe.ckks_ops import encrypted_distance_squared
from src.fhe.secure_compare_relay import (
    RelaySession,
    decode_batch,
    deserialize_public_schemes,
    encode_batch,
)
from src.fhe.serialization import (
    deserialize_ciphertext,
    deserialize_crypto_context,
    deserialize_eval_mult_key,
    deserialize_eval_rotation_keys,
    deserialize_public_key,
    serialize_to_bytes,
)
from src.fido.credential import verify_assertion


app = FastAPI(title="FHE-FIDO-Bio compute service (VM 2)", version="0.1.0")

_cc: Any = None
_pk: Any = None
_templates: dict[str, Any] = {}
_initialised_at: float | None = None
# Per-user FIDO2 public key registry (DER SubjectPublicKeyInfo).
# Populated via /fido/register on enrollment; consumed by /fido/verify
# during /authenticate. Lives only in RAM -- if VM 2 restarts, VM 1
# re-registers all users on next /init (same way it re-uploads
# ciphertext templates).
_fido_pubkeys: dict[str, bytes] = {}

# Threshold² used for masked comparison (distance-oracle
# defense). VM 1 pushes this at /init; VM 2 adds the same per-cycle
# noise r_n to both Dist² and to τ before returning, so the enclave
# only sees masked values and can compare without ever knowing the
# actual distance² or r_n. None = noise injection disabled (legacy
# flow: enclave knows its own τ and just receives ct_dist plain).
_threshold_squared: float | None = None

# Embedding dimension for the /distance rotation-sum. Set by /init from
# VM 1's cfg.model.embedding_dim; defaults to the legacy 128. A wrong
# (too small) value silently truncates the summed slots, so it must
# track the model that produced the ciphertexts.
_embedding_dim: int = 128

# FR-9 dynamic τ: per-user override of the global
# threshold². When _user_thresholds[user_id] is set, /distance uses
# that value instead of the global _threshold_squared (still adds the
# per-cycle r_n mask). Falls back to the global default when no entry
# exists. Updates come in via POST /thresholds/{user_id} from VM 1.
_user_thresholds: dict[str, float] = {}

# FR-9 template EMA: how strongly the existing template is preserved
# when /template/update is called. ct_template' = α * ct_template
# + (1 - α) * ct_live. α=0.95 keeps the template 95 % of its prior
# weight, integrating only 5 % of each new live sample, which over
# tens of cycles drifts the template toward the user's recent
# behaviour while resisting single-cycle outliers.
TEMPLATE_EMA_ALPHA: float = 0.95

# FR-9 depth budget. Each EMA update spends one CKKS mult level on the
# stored template ciphertext. With the depth-2 deploy context, a fresh
# template (level 0) serves /distance (one mult + compress); after one
# update (level 1) /distance still works; after two updates the next
# /distance dies inside OpenFHE with "DropLastElement(): Removing last
# element of DCRTPoly renders it invalid" (observed live 2026-06-10,
# the first day VM 2 actually exposed /template/update). Until template
# refresh is enclave-mediated (decrypt + EMA + fresh re-encrypt inside
# the TEE), updates beyond the budget are skipped, never applied.
MAX_TEMPLATE_UPDATES: int = 1
_template_update_counts: dict[str, int] = {}

# Solution 2 (C1 fix): the server is the Initiator of the 2-party secure
# comparison. It holds the public Paillier/DGK schemes (pushed once at startup by
# VM 1 from the enclave, no secret keys) and, per cycle, the integer mask r it
# added in the encrypted domain. The verdict [Dist^2 <= tau] is computed without
# the enclave ever decrypting the bare margin. Sessions are RAM-only and
# single-replica (same caveat as _templates / _challenges).
_compare_pub_schemes: tuple[Any, Any] | None = None
_compare_sessions: dict[int, dict[str, Any]] = {}
_COMPARE_SESSION_TTL_S: float = 120.0


def _prune_compare_sessions(now: float) -> None:
    stale = [sid for sid, rec in _compare_sessions.items()
             if now - rec["created"] > _COMPARE_SESSION_TTL_S]
    for sid in stale:
        _compare_sessions.pop(sid, None)


class InitRequest(BaseModel):
    cc_b64: str
    pk_b64: str
    eval_mult_b64: str
    eval_rot_b64: str | None = None
    # When VM 1 loaded its keys from disk (keys_dir persistence), it
    # already verified the public key matches what produced the
    # ciphertexts VM 2 still holds. Setting this asks VM 2 to keep
    # those templates instead of wiping them on /init.
    preserve_templates: bool = False
    # Optional: threshold² for masked Dist² comparison. When set,
    # /distance computes ct_dist_masked + ct_threshold_masked using
    # a per-cycle r_n.
    threshold_squared: float | None = None
    # Embedding dimension the rotation-sum must fold over. The default
    # matches the legacy hard-coded value; VM 1 passes its configured
    # cfg.model.embedding_dim so a non-128 model is summed correctly.
    embedding_dim: int = 128
    # optional DCAP quote whose report_data commits to
    # sha256(pk bytes). When an MRENCLAVE pin is configured, /init
    # requires this so a MITM cannot inject its own public key. None in
    # dev mode (no pin), where /init stays open for backward compat.
    quote_b64: str | None = None


class EnrollRequest(BaseModel):
    user_id: str
    ct_b64: str


class DistanceRequest(BaseModel):
    user_id: str
    ct_b64: str
    # Transparent demo only : when true, skip the distance-oracle
    # per-cycle masking and return the real Dist^2 ciphertext. Never set
    # by the production authenticate paths.
    unmask: bool = False


class DistanceResponse(BaseModel):
    ct_b64: str
    compute_ms: float
    # Distance-oracle defense: when noise injection is on,
    # ct_b64 carries (Dist² + r_n) and ct_threshold_b64 carries
    # (τ + r_n). The enclave decrypts both, compares, and never sees
    # r_n or actual Dist² in plain. When noise is off, ct_threshold_b64
    # is null and the enclave uses its own internal τ.
    ct_threshold_b64: str | None = None
    noise_injection: bool = False


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if _cc is not None else "uninitialised",
        "templates": len(_templates),
        "initialised_at": _initialised_at,
    }


@app.post("/init")
def init_context(req: InitRequest) -> dict[str, Any]:
    """Load CryptoContext + PublicKey + EvalMult/Rotation keys.

    Every call to /init wipes the existing template registry. Reason:
    openfhe KeyGen is randomized, so a fresh /init implies a brand-new
    secret key on VM 1. Any ciphertexts encrypted under the previous
    public key cannot be decrypted by the new secret key — keeping
    them around would leave orphan blobs that authentication would
    silently fail on.
    """
    global _cc, _pk, _initialised_at, _threshold_squared, _embedding_dim
    cc_bytes = base64.b64decode(req.cc_b64)
    pk_bytes = base64.b64decode(req.pk_b64)
    mult_bytes = base64.b64decode(req.eval_mult_b64)

    _enforce_strict_attestation(req.quote_b64 is not None)

    # attest the key bundle before trusting it. The
    # quote (when supplied) must commit to sha256(pk_bytes) and, if an
    # MRENCLAVE pin is configured, match it. This runs before the
    # expensive deserialize so a forged bundle is rejected immediately.
    # No quote + no pin = dev mode (open /init, backward compatible);
    # pin set + no quote = reject.
    attested = False
    mr_enclave_hex: str | None = None
    if req.quote_b64 is not None:
        mr_enclave_hex = _verify_quote_binding(
            base64.b64decode(req.quote_b64), pk_bytes
        )
        attested = True
    elif _PINNED_MRENCLAVE_HEX:
        raise HTTPException(
            400,
            "attested /init required: BBMAS_PINNED_MRENCLAVE_HEX is set "
            "but the init bundle carried no quote",
        )

    if req.threshold_squared is not None:
        _threshold_squared = float(req.threshold_squared)

    # If VM 1 reconnects with the *same* persisted CryptoContext, the
    # openfhe global eval-key registry still holds keys under the same
    # keyTag from the previous /init -- a fresh InsertEvalMult/Automorphism
    # call would throw "Can not save ... there is a key vector for the
    # given keyTag". Clear both registries first; the new bytes that
    # follow are the source of truth.
    if _cc is not None:
        try:
            openfhe.ClearEvalMultKeys()
        except Exception:
            pass
        try:
            _cc.ClearEvalAutomorphismKeys()
        except Exception:
            pass

    _cc = deserialize_crypto_context(cc_bytes)
    _pk = deserialize_public_key(pk_bytes)
    deserialize_eval_mult_key(mult_bytes)
    if req.eval_rot_b64:
        rot_bytes = base64.b64decode(req.eval_rot_b64)
        deserialize_eval_rotation_keys(rot_bytes)

    if req.preserve_templates:
        cleared = 0
        kept = len(_templates)
    else:
        cleared = len(_templates)
        _templates.clear()
        kept = 0

    # Commit the embedding dim only after the context/keys above
    # deserialized successfully, so a failed re-init does not leave the
    # global pointing at a dimension the live _cc was not built for.
    _embedding_dim = int(req.embedding_dim)
    _initialised_at = time.time()

    return {
        "status": "initialised",
        "cc_bytes": len(cc_bytes),
        "pk_bytes": len(pk_bytes),
        "eval_mult_bytes": len(mult_bytes),
        "templates_cleared": cleared,
        "templates_kept": kept,
        "noise_injection_enabled": _threshold_squared is not None,
        "embedding_dim": _embedding_dim,
        "attested": attested,
        "mr_enclave_hex": mr_enclave_hex,
    }


@app.get("/users")
def list_users() -> dict[str, list[str]]:
    """Return the user IDs currently enrolled on this peer.

    Used by VM 1 (RemoteFHEServer) to resync its local "is_enrolled"
    registry after a process restart.
    """
    return {"users": sorted(_templates.keys())}


# ---- FIDO2 two-step signature (spec FR-6) ----------------------------------
#
# Trust model: VM 2 trusts the enclave's PrivK_FIDO signature as proof
# that the verdict b came from a legitimate TEE. VM 2
# stores PubK_FIDO at registration time and verifies the assertion
# signature on every authenticate call.

class FidoRegisterRequest(BaseModel):
    user_id: str
    pubkey_der_b64: str  # base64 of X.509 SubjectPublicKeyInfo DER


class FidoVerifyRequest(BaseModel):
    user_id: str
    nonce_hex: str       # 32-byte challenge, hex-encoded (64 chars)
    passed: bool         # verdict reported by the enclave
    signature_b64: str   # base64 of ECDSA P-256 DER signature
    ct_dist_b64: str     # base64 of the ciphertext that was decrypted


@app.post("/fido/register")
def fido_register(req: FidoRegisterRequest) -> dict[str, str]:
    pub_der = base64.b64decode(req.pubkey_der_b64)
    _fido_pubkeys[req.user_id] = pub_der
    return {
        "status": "registered",
        "user_id": req.user_id,
        "pubkey_bytes": str(len(pub_der)),
    }


# ---- FR-6 Step 1: attested FIDO key registration ---------------------------
#
# The plain /fido/register above accepts whatever pubkey the client
# sends. That's fine when VM 1 is fully trusted, but the protocol
# FR-6 Step 1 requires the FIDO public key to be cryptographically
# bound to an enclave attestation: the RP server must only register
# keys that came out of an SGX enclave matching the expected MRENCLAVE
# policy. /fido/register-attested provides this binding by requiring
# a DCAP quote whose report_data field contains sha256(pubkey_der) in
# its first 32 bytes (the enclave worker constructs the quote that
# way; see src/enclave/worker.py _handle_get_quote).
#
# This endpoint does the minimum verification without depending on
# Azure Attestation Service availability: it extracts mr_enclave and
# report_data directly from the quote byte layout, checks
# sha256(pubkey_der) matches, and compares mr_enclave against an
# operator-pinned hex string. The full AAS JWT signature check (Intel
# attestation chain) remains client-side in web/app.js, where it's
# already implemented for the badge UI. A future hardening step would
# add that JWT verification here on VM 2 too -- requires outbound
# internet for JWKS download which the current VNet doesn't allow.

import hashlib as _hashlib_fr6
import os as _os_fr6

# SGX DCAP quote v3 byte layout (Intel SGX SDK reference):
#   0..48:    quote header
#   48..432:  report body (384 bytes)
#     within body: mr_enclave at body offset 64..96
#                  report_data at body offset 320..384
#   432..436: signature data length
#   436..:    signature
_QUOTE_MRENCLAVE_OFFSET = 48 + 64   # 112
_QUOTE_MRENCLAVE_END = 48 + 96      # 144
_QUOTE_REPORT_DATA_OFFSET = 48 + 320  # 368
_QUOTE_REPORT_DATA_END = 48 + 384   # 432

# Operator-pinned MRENCLAVE. Set via BBMAS_PINNED_MRENCLAVE_HEX env
# var; the matching value is also kept in web/app.js so client + RP
# server enforce the same identity. Empty string = no pin check
# (development mode).
_PINNED_MRENCLAVE_HEX: str = _os_fr6.environ.get("BBMAS_PINNED_MRENCLAVE_HEX", "")

# S7: strict attestation. Without a configured pin the server-side quote
# check is only a report_data byte-offset binding -- a shape-conforming
# forgery passes, because the Intel DCAP signature chain is verified by the
# client / Azure Attestation Service, not here. Strict mode fails closed:
# refuse /init and /fido/register-attested unless a pin is set AND a quote
# is present. Off by default (development / backward compatible).
_ATTESTATION_STRICT: bool = _os_fr6.environ.get(
    "BBMAS_ATTESTATION_STRICT", "").strip().lower() not in ("", "0", "false", "no")


def _enforce_strict_attestation(has_quote: bool) -> None:
    """In strict mode, refuse to proceed without a pinned MRENCLAVE and a quote.

    No-op in development mode (the default), preserving backward compatibility;
    in strict mode an unset pin is a 500 (misconfiguration) and a missing quote
    is a 403, so an unverifiable bundle is never silently accepted.
    """
    if not _ATTESTATION_STRICT:
        return
    if not _PINNED_MRENCLAVE_HEX:
        raise HTTPException(
            500,
            "strict attestation enabled (BBMAS_ATTESTATION_STRICT) but no "
            "BBMAS_PINNED_MRENCLAVE_HEX is configured; refusing to accept an "
            "unverifiable bundle",
        )
    if not has_quote:
        raise HTTPException(
            403,
            "strict attestation requires a DCAP quote bound to the pinned "
            "MRENCLAVE",
        )


def _verify_quote_binding(quote: bytes, bound_value: bytes) -> str:
    """Verify a DCAP quote binds ``bound_value`` and matches the pin.

    Checks, in order:
      1. the quote is long enough to contain a report body,
      2. ``sha256(bound_value)`` equals the first 32 bytes of the
         quote's report_data (the enclave commits the value it is
         vouching for there),
      3. when an MRENCLAVE pin is configured, the quote's mr_enclave
         matches it.

    Returns the mr_enclave hex on success; raises HTTPException(400/403)
    otherwise. This is the shared core behind /fido/register-attested
    and the attested /init path. It validates the quote's *claimed*
    fields by byte layout; the Intel DCAP signature-chain check (real
    DCAP) is a separate, deployment-side step.
    """
    if len(quote) < _QUOTE_REPORT_DATA_END:
        raise HTTPException(
            400,
            f"quote too short: {len(quote)} bytes, need >= "
            f"{_QUOTE_REPORT_DATA_END}",
        )
    mre_hex = quote[_QUOTE_MRENCLAVE_OFFSET:_QUOTE_MRENCLAVE_END].hex()
    rd = quote[_QUOTE_REPORT_DATA_OFFSET:_QUOTE_REPORT_DATA_END]
    if rd[:32] != _hashlib_fr6.sha256(bound_value).digest():
        raise HTTPException(
            400,
            "report_data binding failed: sha256(bound value) does not "
            "match the first 32 bytes of the quote's report_data",
        )
    if _PINNED_MRENCLAVE_HEX:
        pinned_norm = _PINNED_MRENCLAVE_HEX.lower().lstrip("0x")
        if mre_hex.lower() != pinned_norm:
            raise HTTPException(
                403,
                f"mr_enclave pin mismatch: quote reports {mre_hex!r}, "
                f"server-pinned value is {pinned_norm!r}",
            )
    return mre_hex


class FidoRegisterAttestedRequest(BaseModel):
    user_id: str
    pubkey_der_b64: str
    quote_b64: str  # raw DCAP quote bytes


@app.post("/fido/register-attested")
def fido_register_attested(req: FidoRegisterAttestedRequest) -> dict[str, Any]:
    pub_der = base64.b64decode(req.pubkey_der_b64)
    quote = base64.b64decode(req.quote_b64)

    _enforce_strict_attestation(has_quote=True)

    # Binding: sha256(pubkey_der) must equal report_data[:32], and (when
    # configured) the quote's mr_enclave must match the operator pin.
    mre_hex = _verify_quote_binding(quote, pub_der)

    # All checks passed -- store the pubkey for /fido/verify.
    _fido_pubkeys[req.user_id] = pub_der
    return {
        "status": "registered_attested",
        "user_id": req.user_id,
        "pubkey_bytes": len(pub_der),
        "mr_enclave_hex": mre_hex,
        "mr_enclave_pinned": bool(_PINNED_MRENCLAVE_HEX),
        "quote_bytes": len(quote),
    }


@app.post("/fido/verify")
def fido_verify(req: FidoVerifyRequest) -> dict[str, Any]:
    if req.user_id not in _fido_pubkeys:
        raise HTTPException(404, f"user {req.user_id!r} has no registered pubkey")
    try:
        nonce = bytes.fromhex(req.nonce_hex)
    except ValueError as e:
        raise HTTPException(400, f"nonce_hex parse: {e}") from e
    if len(nonce) != 32:
        raise HTTPException(400, f"nonce must be 32 bytes, got {len(nonce)}")
    pub_der = _fido_pubkeys[req.user_id]
    signature = base64.b64decode(req.signature_b64)
    ct_dist_bytes = base64.b64decode(req.ct_dist_b64)
    accepted = verify_assertion(
        pubkey_der=pub_der,
        verdict=bool(req.passed),
        nonce=nonce,
        ct_dist_bytes=ct_dist_bytes,
        signature_der=signature,
        user_id=req.user_id,  # S5: reject a signature minted for a different user
    )
    return {
        "accepted": accepted,
        "user_id": req.user_id,
        "pubkey_bytes": len(pub_der),
        "signature_bytes": len(signature),
    }


@app.post("/enroll", status_code=201)
def enroll(req: EnrollRequest) -> dict[str, str]:
    if _cc is None:
        raise HTTPException(503, "not initialised; call /init first")
    ct = deserialize_ciphertext(base64.b64decode(req.ct_b64))
    _templates[req.user_id] = ct
    # A fresh (level-0) template restores the full FR-9 update budget.
    _template_update_counts.pop(req.user_id, None)
    return {"status": "enrolled", "user_id": req.user_id}


@app.delete("/templates/{user_id}", status_code=204)
def delete_template(user_id: str) -> None:
    if user_id not in _templates:
        raise HTTPException(404, f"user {user_id!r} not enrolled")
    del _templates[user_id]
    _template_update_counts.pop(user_id, None)


@app.post("/reset", status_code=204)
def reset() -> None:
    _templates.clear()
    _template_update_counts.clear()


@app.post("/distance", response_model=DistanceResponse)
def compute_distance(req: DistanceRequest) -> DistanceResponse:
    if _cc is None:
        raise HTTPException(503, "not initialised")
    if req.user_id not in _templates:
        raise HTTPException(404, f"user {req.user_id!r} not enrolled")
    ct_live = deserialize_ciphertext(base64.b64decode(req.ct_b64))

    t0 = time.perf_counter()
    ct_dist = encrypted_distance_squared(
        _cc, _templates[req.user_id], ct_live, vector_dim=_embedding_dim
    )
    compute_ms = (time.perf_counter() - t0) * 1000.0

    ct_threshold_b64: str | None = None
    noise_on = False
    # FR-9 dynamic τ: prefer per-user override when present, fall back
    # to the global default. The masking r_n is still applied so the
    # enclave never sees the user-specific τ in plain either.
    tau_for_this_user = _user_thresholds.get(req.user_id, _threshold_squared)
    if tau_for_this_user is not None and _pk is not None and not req.unmask:
        # Distance-oracle defense — per-cycle masking.
        # Pick a fresh r_n large enough to dominate the legitimate
        # Dist² dynamic range ([0, ~1.5] for L2-normalised embeddings).
        # r_n drawn from [0, 1000); the masked sum is uniform-ish in
        # [0, 1000] and reveals nothing about whether Dist² is above
        # or below τ. The threshold comparison is preserved exactly
        # because both sides get the same r_n added.
        import secrets as _secrets
        r_n = _secrets.randbelow(1_000_000) / 1000.0  # uniform [0, 1000)

        # Pad to N/2 slots so MakeCKKSPackedPlaintext stays happy;
        # only slot 0 carries the actual masking term that aligns
        # with the rotation-sum output of encrypted_distance_squared.
        slot_count = _cc.GetRingDimension() // 2
        zero_pad = [0.0] * (slot_count - 1)

        # ct_dist + Enc_PK(r_n) — homomorphic add of a fresh encryption.
        pt_r_n = _cc.MakeCKKSPackedPlaintext([r_n, *zero_pad])
        ct_r_n = _cc.Encrypt(_pk, pt_r_n)
        ct_dist_masked = _cc.EvalAdd(ct_dist, ct_r_n)

        # Fresh encryption of (τ + r_n) — the enclave will decrypt
        # this and compare against the masked Dist². Both have
        # exactly the same r_n added so the comparison is preserved.
        pt_tau_r_n = _cc.MakeCKKSPackedPlaintext(
            [tau_for_this_user + r_n, *zero_pad]
        )
        ct_tau_masked = _cc.Encrypt(_pk, pt_tau_r_n)

        ct_dist = ct_dist_masked
        ct_threshold_b64 = base64.b64encode(serialize_to_bytes(ct_tau_masked)).decode()
        noise_on = True

    out_bytes = serialize_to_bytes(ct_dist)
    return DistanceResponse(
        ct_b64=base64.b64encode(out_bytes).decode(),
        compute_ms=compute_ms,
        ct_threshold_b64=ct_threshold_b64,
        noise_injection=noise_on,
    )


# --------------------------------------------------------------------------
# Solution 2 (C1 fix): blinded distance + 2-party secure comparison. The server
# blinds Enc(Dist^2) in the encrypted domain and runs the Initiator half so the
# enclave only ever decrypts a uniform blinded share and the parties jointly
# learn ONLY the verdict bit. Additive to the legacy /distance path above.
# --------------------------------------------------------------------------

class BlindDistanceResponse(BaseModel):
    ct_b64: str          # Enc(Dist^2 + r/2^k), the only ciphertext sent on
    session_id: int      # correlates this cycle's mask r with /compare/*
    compute_ms: float


class CompareSchemesRequest(BaseModel):
    schemes_b64: str     # serialized public (Paillier, DGK) schemes from VM 1


class CompareStepRequest(BaseModel):
    session_id: int
    batch_b64: str = ""  # relayed message batch (base64 of encode_batch output)


class CompareStepResponse(BaseModel):
    batch_b64: str
    done: bool


@app.post("/compare/schemes")
def compare_schemes(req: CompareSchemesRequest) -> dict[str, Any]:
    """Receive the enclave's PUBLIC Paillier/DGK schemes (no secret keys) once at
    startup. VM 1 pulls them from the enclave and pushes them here so the server
    can encrypt y = round(tau*2^k) + r before the per-cycle relay begins."""
    global _compare_pub_schemes
    _compare_pub_schemes = deserialize_public_schemes(base64.b64decode(req.schemes_b64))
    return {"status": "ok"}


@app.post("/distance/blind", response_model=BlindDistanceResponse)
def distance_blind(req: DistanceRequest) -> BlindDistanceResponse:
    """Compute Enc(Dist^2) then additively blind it in the encrypted domain:
    Enc(Dist^2 + r/2^k), r a fresh integer mask. Stores r + the quantized
    threshold under a fresh session_id for the secure comparison; returns the
    single blinded ciphertext. The enclave will decrypt only the masked share."""
    if _cc is None:
        raise HTTPException(503, "not initialised")
    if req.user_id not in _templates:
        raise HTTPException(404, f"user {req.user_id!r} not enrolled")
    tau = _user_thresholds.get(req.user_id, _threshold_squared)
    if tau is None:
        raise HTTPException(400, "no threshold set; cannot run secure comparison")

    ct_live = deserialize_ciphertext(base64.b64decode(req.ct_b64))
    t0 = time.perf_counter()
    # compress_to=2 (not the legacy default 1): the encrypted-domain mask added
    # by blind_distance_ct is ~2^(mask_bits-k) ~= 2^32, which overflows a single
    # ~2^60 RNS limb at scale 2^40 and corrupts the recovered share. Keeping 2
    # limbs gives enough modulus to hold Dist^2 + mask exactly (verified:
    # tests/test_secure_compare.py::test_post_distance_blind_recovers_exactly).
    # The legacy masked /distance keeps compress_to=1 (its ~10-bit r_n fits).
    ct_dist = encrypted_distance_squared(
        _cc, _templates[req.user_id], ct_live, vector_dim=_embedding_dim,
        compress_to=2,
    )
    ct_blinded, r = sc.blind_distance_ct(
        _cc, ct_dist, k=sc.DEFAULT_K, mask_bits=sc.DEFAULT_MASK_BITS
    )
    compute_ms = (time.perf_counter() - t0) * 1000.0

    now = time.time()
    _prune_compare_sessions(now)
    session_id = secrets.randbits(62)
    _compare_sessions[session_id] = {
        "r": r,
        "tau_q": sc.quantize(float(tau), k=sc.DEFAULT_K),
        "session": None,     # InitiatorSession built lazily at /compare/init
        "created": now,
    }
    return BlindDistanceResponse(
        ct_b64=base64.b64encode(serialize_to_bytes(ct_blinded)).decode(),
        session_id=session_id,
        compute_ms=compute_ms,
    )


def _compare_step(session_id: int, batch_b64: str, *, init: bool) -> CompareStepResponse:
    if _compare_pub_schemes is None:
        raise HTTPException(503, "compare schemes not provisioned (startup /compare/schemes missing)")
    rec = _compare_sessions.get(session_id)
    if rec is None:
        raise HTTPException(404, f"unknown compare session {session_id}")
    if init:
        if rec.get("session") is not None:
            raise HTTPException(409, f"compare session {session_id} already initialised")
        y = rec["tau_q"] + rec["r"]
        pub_paillier, pub_dgk = _compare_pub_schemes
        session = RelaySession(lambda comm: sc.initiator_compare(
            comm, l_bits=sc.comparison_bit_length(), y_value=y,
            scheme_paillier=pub_paillier, scheme_dgk=pub_dgk,
            other_party="enclave", session_id=1,
        ))
        session.start()
        rec["session"] = session
    else:
        session = rec.get("session")
        if session is None:
            raise HTTPException(409, f"compare session {session_id} not initialised")

    session.deliver(decode_batch(base64.b64decode(batch_b64)) if batch_b64 else {})
    batch = session.pump()
    done = session.done
    if done:
        _compare_sessions.pop(session_id, None)
    return CompareStepResponse(
        batch_b64=base64.b64encode(encode_batch(batch)).decode(), done=done,
    )


@app.post("/compare/init", response_model=CompareStepResponse)
def compare_init(req: CompareStepRequest) -> CompareStepResponse:
    """Start the Initiator half: form y = tau_q + r, consume the enclave's first
    relayed batch (Enc(d) + public schemes), return the server's first message."""
    return _compare_step(req.session_id, req.batch_b64, init=True)


@app.post("/compare/round", response_model=CompareStepResponse)
def compare_round(req: CompareStepRequest) -> CompareStepResponse:
    """Advance the Initiator half with the enclave's relayed batch."""
    return _compare_step(req.session_id, req.batch_b64, init=False)


# ---- FR-9 EMA template update + dynamic τ -----------------------------

class TemplateUpdateRequest(BaseModel):
    user_id: str
    ct_live_b64: str
    alpha: float | None = None  # override TEMPLATE_EMA_ALPHA


class TemplateUpdateResponse(BaseModel):
    status: str
    user_id: str
    alpha: float
    template_bytes_before: int
    template_bytes_after: int
    compute_ms: float


@app.post("/template/update", response_model=TemplateUpdateResponse)
def template_update(req: TemplateUpdateRequest) -> TemplateUpdateResponse:
    """In-FHE EMA template update.

    ``ct_template' = α * ct_template + (1 - α) * ct_live``

    Both operations happen in CKKS; we never see either plaintext.
    VM 1 calls this after a successful authenticate cycle. The
    plaintext multiplication by α uses ``EvalMult`` with a constant
    scalar plaintext, which adds 1 mult depth -- our context has
    depth 2 budget so this is comfortable as long as we update from a
    fresh ct_live (depth 0) rather than a re-used downstream
    ciphertext.
    """
    if _cc is None or _pk is None:
        raise HTTPException(503, "not initialised")
    if req.user_id not in _templates:
        raise HTTPException(404, f"user {req.user_id!r} not enrolled")
    alpha = float(req.alpha) if req.alpha is not None else TEMPLATE_EMA_ALPHA
    if not (0.0 < alpha < 1.0):
        raise HTTPException(400, f"alpha must be in (0, 1), got {alpha!r}")

    # Depth budget guard: applying this update would leave the template
    # at a level where the next /distance mult cannot complete. Keep the
    # current template and tell the caller the drift was skipped.
    if _template_update_counts.get(req.user_id, 0) >= MAX_TEMPLATE_UPDATES:
        bytes_now = len(serialize_to_bytes(_templates[req.user_id]))
        return TemplateUpdateResponse(
            status="skipped",
            user_id=req.user_id,
            alpha=alpha,
            template_bytes_before=bytes_now,
            template_bytes_after=bytes_now,
            compute_ms=0.0,
        )

    ct_live = deserialize_ciphertext(base64.b64decode(req.ct_live_b64))
    ct_old = _templates[req.user_id]
    bytes_before = len(serialize_to_bytes(ct_old))

    t0 = time.perf_counter()
    # ct_new = α * ct_old + (1 - α) * ct_live
    # OpenFHE EvalMult on a ciphertext + scalar plaintext.
    ct_old_scaled = _cc.EvalMult(ct_old, alpha)
    ct_live_scaled = _cc.EvalMult(ct_live, 1.0 - alpha)
    ct_new = _cc.EvalAdd(ct_old_scaled, ct_live_scaled)
    compute_ms = (time.perf_counter() - t0) * 1000.0

    _templates[req.user_id] = ct_new
    _template_update_counts[req.user_id] = (
        _template_update_counts.get(req.user_id, 0) + 1
    )
    bytes_after = len(serialize_to_bytes(ct_new))
    return TemplateUpdateResponse(
        status="updated",
        user_id=req.user_id,
        alpha=alpha,
        template_bytes_before=bytes_before,
        template_bytes_after=bytes_after,
        compute_ms=compute_ms,
    )


class ThresholdUpdateRequest(BaseModel):
    threshold_squared: float


@app.post("/thresholds/{user_id}")
def threshold_set(user_id: str, req: ThresholdUpdateRequest) -> dict[str, Any]:
    """FR-9 dynamic τ: set a per-user threshold² override.

    Subsequent /distance calls for this user_id will use this value
    instead of the global threshold² (still masked with the per-cycle
    r_n so the enclave never sees the per-user τ in plain either).
    """
    _user_thresholds[user_id] = float(req.threshold_squared)
    return {
        "status": "set",
        "user_id": user_id,
        "threshold_squared": float(req.threshold_squared),
    }


@app.get("/thresholds/{user_id}")
def threshold_get(user_id: str) -> dict[str, Any]:
    return {
        "user_id": user_id,
        "threshold_squared": _user_thresholds.get(user_id, _threshold_squared),
        "is_per_user_override": user_id in _user_thresholds,
    }


@app.delete("/thresholds/{user_id}", status_code=204)
def threshold_clear(user_id: str) -> None:
    _user_thresholds.pop(user_id, None)
