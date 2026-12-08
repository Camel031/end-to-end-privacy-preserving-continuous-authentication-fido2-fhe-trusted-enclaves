"""FastAPI server for FHE-FIDO-Bio enrollment and authentication.

Configuration is loaded from a YAML file. By default the path is
`configs/default.yaml` for backwards compatibility with the original
prototype; set the `FHE_FIDO_CONFIG` environment variable to point at
`configs/deploy.yaml` (or any other config) when running the trained
production model.

The /authenticate endpoint returns per-stage timings (in milliseconds)
so latency can be measured without a separate hook. The /metrics
endpoint returns the configured threshold and a few static facts about
the deployed model for verification at runtime.
"""
from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.enclave.enclave_engine import EnclaveEngine
from src.enclave.threshold_judge import ThresholdJudge
from src.fhe.fhe_server import FHEServer
from src.fhe_remote.enclave_backed import (
    MOBILE3_REMOTE_PREFIX,
    MOBILE_REMOTE_PREFIX,
    EnclaveBackedRemoteFHEServer,
    _mobile_base_id,
)
from src.fhe_remote.remote_client import RemoteFHEServer
from src.server.confidence import match_confidence
from src.server.enclave_client import EnclaveClient
from src.server.enroll_quality import assert_enrollment_quality
from src.server.mobile_engine import MobileBiometricEngine
from src.server.webauthn_routes import router as webauthn_router

app = FastAPI(title="FHE-FIDO-Bio", version="0.1.0")
app.include_router(webauthn_router)

# Browser-side demo (web/) lives on the same origin in the default
# deployment, but allow any origin so a developer can serve the static
# HTML from a different port if desired.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_WEB_DIR = Path(__file__).resolve().parents[2] / "web"
if _WEB_DIR.is_dir():
    app.mount("/web", StaticFiles(directory=str(_WEB_DIR)), name="web")

# Global components — initialized on startup.
#
# Two execution modes:
#   - Legacy ("in-process"): _engine, _server (RemoteFHEServer or FHEServer),
#     _judge all live in this Python process. Secret key is in this
#     process's memory. _enclave_client is None.
#   - Enclave worker (cfg.enclave.use_worker = true): cryptographic
#     operations (ONNX inference, CKKS encrypt/decrypt, threshold
#     compare) are RPC'd to a Gramine-SGX worker process via
#     _enclave_client. _server is EnclaveBackedRemoteFHEServer.
#     _engine and _judge are None because their work happens inside the
#     enclave; this process only handles HTTP, NDJSON streaming, and
#     ciphertext shuffling between client/RP server.
_engine: EnclaveEngine | None = None
_server: FHEServer | RemoteFHEServer | EnclaveBackedRemoteFHEServer | None = None
_judge: ThresholdJudge | None = None
_enclave_client: EnclaveClient | None = None
_enclave_threshold: float = 0.0
_threshold_source: str = "uninitialized"
_fhe_poly_degree: int = 0
_fhe_scale_bits: int = 0
# Phase D7: BB-MAS tablet mobile path. Lives in this uvicorn process,
# NOT inside the Gramine-SGX enclave. FR-4 / NFR-6 are NOT satisfied
# for this host fallback; when the enclave worker is configured the mobile
# path goes through it instead (src/fhe_remote/enclave_backed.py).
_mobile_engine: MobileBiometricEngine | None = None
# EER operating point of the best swept concat-fusion weight vector
# (top2_keystroke0.70_accel) in docs/eval/bbmas_tablet_4modal_eer.json.
# Was 0.4 (uncalibrated); corrected to the actual swept threshold so the
# live verdict matches the 8.32 % EER number.
_mobile_threshold: float = 0.358968171773016
# Host override of the mobile operating point via BBMAS_MOBILE_THRESHOLD_SQUARED.
# The swept τ² above is calibrated on BB-MAS tablet capture; real
# phone-browser capture (soft-keyboard timing + DeviceMotion) is out of
# that distribution, so genuine users get false-rejected at the tablet τ.
# This env loosens/tightens the operating point WITHOUT a re-train: it is
# used by the host-side mobile demo judge AND pushed to VM 2 as the
# per-user τ² at mobile enrol (so re-enrolment picks it up for the
# production /authenticate/mobile path too).
_mobile_threshold_sq_env = os.environ.get("BBMAS_MOBILE_THRESHOLD_SQUARED")
if _mobile_threshold_sq_env is not None:
    _mobile_threshold = float(_mobile_threshold_sq_env) ** 0.5
# Touch-zeroed 3-modal fallback operating point (L2), for the passive /
# continuous auth route where the probe carries no touch. Default is the HMOG
# "drop_touch" VALIDATION EER operating point (docs/eval/hmog_4modal_eer_val.json
# fusion_sweep label "drop_touch", val EER 5.22%); overridden at startup from
# configs/deploy_hmog.yaml enclave.mobile.threshold_3 when present. Because the
# touch-zeroed equal-weight fusion is geometrically identical to drop_touch after
# L2 renorm, this is the correct operating point for the 512-d touch-zeroed
# route. The FHE verdict compares SQUARED distance, so the deployed value is
# _mobile_threshold_3 ** 2. Env BBMAS_MOBILE_THRESHOLD3_SQUARED loosens/tightens
# it without a re-train, mirroring BBMAS_MOBILE_THRESHOLD_SQUARED.
_mobile_threshold_3: float = 0.32483028347139525
_mobile_threshold3_sq_env = os.environ.get("BBMAS_MOBILE_THRESHOLD3_SQUARED")
if _mobile_threshold3_sq_env is not None:
    _mobile_threshold_3 = float(_mobile_threshold3_sq_env) ** 0.5
# FW-mobile: True when the enclave worker serves the fused four-modal
# encoder (worker health mobile_enabled). The mobile endpoints then run
# through enclave fused-embed + VM 2 masked distance + enclave masked
# judge, and _mobile_engine is only a plaintext fallback.
_mobile_in_enclave: bool = False
# Ordered modality list the enclave fuses, captured from worker health at
# startup (empty until then). On the enclave path _mobile_engine may be None,
# so this is the source of truth for which feature arrays to require/forward
# and for sizing the VM 2 distance fold. Empty -> fall back to keystroke+accel.
_mobile_enclave_modalities: list[str] = []
# Transparent demo : when enabled, /authenticate/demo
# reveals the real Dist^2 + a graded confidence via the unmasked path.
# Default OFF (privacy-strict, 2026-07-03): the demo path stays verdict-only.
# An operator sets BBMAS_TRANSPARENT_DEMO=1 only for a live demonstration; the
# reported/production deployment runs with it off so no plaintext Dist^2 or
# graded margin is ever exposed by the host.
_transparent_demo_enabled: bool = os.environ.get("BBMAS_TRANSPARENT_DEMO", "0") == "1"
# Solution 2 (C1 fix): when set, the enclave verdict path runs the 2-party
# secure comparison (only the verdict bit leaks) instead of the masked-distance
# judge (which lets an in-enclave side channel recover the exact margin). This
# is the production default: the deploy runbook sets BBMAS_SECURE_COMPARE=1, and
# an enclave-backed server started without it warns loudly at startup (see the
# A1 fail-safe below) because the masked path is C1-vulnerable and test-only.
# The code default stays "0" because app-level 2PC structurally needs the
# two-VM relay (run_secure_compare POSTs to VM 2), so a single-process or local
# run cannot use it. Requires the EnclaveBacked server and a worker built with
# the secure_compare ops. Gates four masked call sites: /authenticate,
# /authenticate/trivium, /authenticate/stream, and the one-shot demo verdict.
_secure_compare_enabled: bool = os.environ.get("BBMAS_SECURE_COMPARE", "0") == "1"
# Host-side override of the match threshold² via BBMAS_THRESHOLD_SQUARED.
# The enclave hash-pins configs/deploy.yaml, so its threshold cannot be
# changed without re-signing; this env lets an operator tighten/loosen the
# operating point without an enclave rebuild. When set it is both pushed to
# VM 2 for the production masked compare AND used for the transparent demo
# accept/confidence (which otherwise inherit the enclave's internal τ²).
# None -> fall back to the deploy.yaml / enclave value.
_demo_threshold_squared: float | None = None
# Fallback fused-embedding width for the mobile path (concat of up to
# 4x128 = 512). The ACTUAL fold width used for VM 2's rotation-sum is derived
# at startup from the worker's reported modality count (N * embedding_dim); this
# constant is only the fallback when the worker reports no modality list. A
# 4-modal fused vector needs VM 2 rotation keys up to shift 256, which the
# enclave context is sized for at boot (worker._load_components).
_MOBILE_FUSED_DIM = 512
# Phase D6 Item 3 — DCAP-lite attestation cache. Populated at startup
# from gramine.sig (MRENCLAVE / mr_signer) and from the enclave
# worker (FIDO pubkey). Used by GET /attestation.
_mrenclave_hex: str = ""
_mrsigner_hex: str = ""
_fido_pubkey_b64: str = ""


def _extract_mrenclave_from_sigstruct() -> tuple[str, str]:
    """Run gramine-sgx-sigstruct-view on the deployed enclave sigstruct.

    Returns (mr_enclave_hex, mr_signer_hex). Returns ("", "") if the
    sig file is missing (e.g., dev box without SGX) or the tool isn't
    installed. uvicorn doesn't refuse to start in that case — the
    /attestation endpoint just reports empty fields and the browser
    can degrade gracefully.
    """
    import subprocess
    sig_path = Path(__file__).resolve().parents[2] / "src" / "enclave" / "gramine.sig"
    if not sig_path.is_file():
        return "", ""
    try:
        out = subprocess.run(
            ["gramine-sgx-sigstruct-view", str(sig_path)],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return "", ""
    mr_enclave = ""
    mr_signer = ""
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("mr_enclave:"):
            mr_enclave = line.split(":", 1)[1].strip()
        elif line.startswith("mr_signer:"):
            mr_signer = line.split(":", 1)[1].strip()
    return mr_enclave, mr_signer


def _event(**kwargs: Any) -> str:
    """Render one newline-delimited JSON event for a streaming response."""
    return json.dumps(kwargs, ensure_ascii=False) + "\n"


def _fhe_topology() -> tuple[str, str | None]:
    """Return (fhe_mode, fhe_backend) for the active server backend."""
    if isinstance(_server, (RemoteFHEServer, EnclaveBackedRemoteFHEServer)):
        return "remote", _server.remote_url
    return "local", None


def _current_threshold() -> float:
    """Return the active threshold² regardless of which backend is in use."""
    if _judge is not None:
        return float(_judge.threshold)
    return _enclave_threshold


def _is_enrolled(user_id: str) -> bool:
    return _server is not None and user_id in _server.templates


class EnrollRequest(BaseModel):
    user_id: str
    keystrokes: list[list[float]]  # shape: (n_keystrokes, num_features)


class AuthRequest(BaseModel):
    user_id: str
    keystrokes: list[list[float]]
    # Optional FIDO2 challenge nonce (32 bytes, hex-encoded, 64 chars).
    # When present, the enclave signs (verdict || nonce ||
    # sha256(ct_dist)) and VM 2 /fido/verify validates the signature.
    # When absent, /authenticate falls back to the pre-FIDO flow.
    nonce_hex: str | None = None


class StageTimings(BaseModel):
    onnx_inference_ms: float
    ckks_encrypt_ms: float
    fhe_distance_ms: float
    threshold_judge_ms: float
    secure_compare_ms: float = 0.0
    total_ms: float


# ----- Mobile (BB-MAS tablet keystroke + accel) request/response models -----
#
# Both modalities are required. Width of each row must match what the
# trained encoder expects:
#   keystroke: 5 features  [hold, inter, press_lat, release_lat, key_id]
#   accel:     4 features  [dt_norm, ax, ay, az]
# When the enclave worker serves the fused encoder (_mobile_in_enclave),
# the endpoints run through the protected pipeline and the response
# carries ``protected=true`` with the verdict only -- no distance,
# threshold, or masked value crosses back to the host. The legacy
# host-process path (``protected=false``) keeps the plaintext
# diagnostic fields.


class MobileEnrollRequest(BaseModel):
    user_id: str
    keystroke_features: list[list[float]]
    accel_features: list[list[float]]
    # Optional extra modalities for the 4-modal fused path. Required only
    # when the deployed engine is configured for them (engine.modalities).
    touch_features: list[list[float]] | None = None
    gyro_features: list[list[float]] | None = None


class MobileAuthRequest(BaseModel):
    user_id: str
    keystroke_features: list[list[float]]
    accel_features: list[list[float]]
    touch_features: list[list[float]] | None = None
    gyro_features: list[list[float]] | None = None
    # Optional FIDO2 challenge nonce (32 bytes, hex-encoded). Only
    # honoured on the enclave path, mirroring /authenticate: the
    # enclave signs (verdict || nonce || sha256(ct_dist)) and VM 2
    # /fido/verify validates the signature.
    nonce_hex: str | None = None


class MobileEnrollResponse(BaseModel):
    status: str
    user_id: str
    n_enrol_samples: int
    fused_embedding_dim: int | None = None
    # Per-modality dims are plaintext-path diagnostics; the enclave
    # path only ever sees the fused ciphertext, so they stay None.
    ks_embedding_dim: int | None = None
    accel_embedding_dim: int | None = None
    protected: bool = False
    ciphertext_bytes: int | None = None


class MobileAuthResponse(BaseModel):
    verdict: bool
    # Plaintext diagnostics (legacy host-process path only). On the
    # enclave path NFR-6 holds: the host never sees the fused or
    # per-modality distances, so these stay None. The enclave masked
    # judge now returns verdict only (no masked Dist²/τ), so the
    # protected path surfaces nothing but the accept/reject bit.
    score: float | None = None
    threshold: float | None = None
    ks_distance: float | None = None
    accel_distance: float | None = None
    ks_weight: float | None = None
    accel_weight: float | None = None
    # N-modal generalisation of the per-modality diagnostics above.
    modalities: list[str] | None = None
    distances: dict[str, float] | None = None
    weights: dict[str, float] | None = None
    user_id: str
    protected: bool = False
    fido_accepted: bool | None = None
    timings: StageTimings | None = None


# ----- FIDO2 challenge issuance -----
#
# In-memory dict, single-process, NOT for production multi-replica
# deployment. Maps nonce_hex -> (issued_at, consumed). TTL is enforced
# at /authenticate time; consumed nonces stay in the dict until TTL
# expiry to detect replay attempts within the window.
_CHALLENGE_TTL_S = 60.0
_challenges: dict[str, tuple[float, bool]] = {}


def _issue_challenge() -> str:
    """Generate a fresh 32-byte nonce, record it, return hex string."""
    nonce_hex = secrets.token_hex(32)  # 32 bytes = 64 hex chars
    _challenges[nonce_hex] = (time.time(), False)
    # Garbage-collect old entries opportunistically.
    cutoff = time.time() - _CHALLENGE_TTL_S
    for k in list(_challenges.keys()):
        if _challenges[k][0] < cutoff:
            del _challenges[k]
    return nonce_hex


def _consume_challenge(nonce_hex: str) -> bool:
    """Mark a nonce as used. Returns False if missing, expired, or replayed."""
    entry = _challenges.get(nonce_hex)
    if entry is None:
        return False
    issued_at, consumed = entry
    if consumed:
        return False
    if time.time() - issued_at > _CHALLENGE_TTL_S:
        del _challenges[nonce_hex]
        return False
    _challenges[nonce_hex] = (issued_at, True)
    return True


# ----- FR-7: Chained nonce derivation -----
#
# Plain random per-cycle nonces (the legacy _issue_challenge path) are
# replay-safe within their TTL but cannot prove the nonce sequence
# came from this server in this order. A chained derivation
#
#     nonce_{n+1} = HMAC_SHA256(server_seed,
#                               nonce_n || verdict_n_byte || user_id)[:32]
#
# binds each cycle to the previous one: a man-in-the-middle who
# captures nonce_n cannot fabricate nonce_{n+1} without server_seed,
# and the server can verify the chain integrity on every authenticate
# call by re-derivation. server_seed is generated once per process
# start and never leaves the host.
import hashlib as _hashlib
import hmac as _hmac

_CHAIN_SEED: bytes = secrets.token_bytes(32)
_CHAIN_HEAD: dict[str, str] = {}


def _derive_next_nonce(user_id: str, prev_nonce_hex: str, prev_verdict: bool) -> str:
    """Derive nonce_{n+1} from (server_seed, nonce_n, verdict_n, user_id)."""
    msg = (
        bytes.fromhex(prev_nonce_hex)
        + (b"\x01" if prev_verdict else b"\x00")
        + user_id.encode("utf-8")
    )
    digest = _hmac.new(_CHAIN_SEED, msg, _hashlib.sha256).digest()
    return digest[:32].hex()


def _issue_chained_challenge(user_id: str, prev_nonce_hex: str | None,
                              prev_verdict: bool) -> str:
    """Return the next nonce in this user's chain, or fresh root if no prev."""
    if prev_nonce_hex is None or user_id not in _CHAIN_HEAD:
        # Chain root -- behave like _issue_challenge but also seed the chain.
        nonce_hex = secrets.token_hex(32)
        _challenges[nonce_hex] = (time.time(), False)
        _CHAIN_HEAD[user_id] = nonce_hex
        return nonce_hex
    expected = _CHAIN_HEAD[user_id]
    if expected != prev_nonce_hex:
        # The caller's chain is stale -- reset.
        nonce_hex = secrets.token_hex(32)
        _challenges[nonce_hex] = (time.time(), False)
        _CHAIN_HEAD[user_id] = nonce_hex
        return nonce_hex
    next_nonce = _derive_next_nonce(user_id, prev_nonce_hex, prev_verdict)
    _challenges[next_nonce] = (time.time(), False)
    _CHAIN_HEAD[user_id] = next_nonce
    return next_nonce


# ----- FR-8: Trust decay + lockout -----
#
# Per-user behavioural-trust state. Every authenticate verdict drives
# an exponential-moving-average trust score; a long fail streak
# triggers a hard lockout. The state lives only in memory of this
# uvicorn process (single replica, no shared store) -- the same
# trade-off as _challenges. Reset semantics match: process restart
# wipes everyone clean.
#
#   trust_score:  EMA in [0, 1]. 1 = fully trusted, 0 = fully untrusted.
#   fail_streak:  consecutive_failed_authenticates. Reset on pass.
#   locked_until: epoch_ms; if > now, all authenticate calls 403.
#
# Decay/recovery:
#   pass  -> trust  := (1 - α_pass) * trust + α_pass * 1.0   // EMA toward 1.0
#            streak := 0
#   fail  -> trust  := (1 - α_fail) * trust                  // EMA toward 0.0
#            streak += 1
#   lock when streak >= TRUST_FAIL_STREAK_LOCK OR trust < TRUST_FLOOR
#
# The streak limit is the primary, hard guarantee against a sustained
# impostor: 5 consecutive rejections always lock, independent of the EMA
# value. The trust floor is a SECONDARY catch for gradual erosion (mixed
# pass/fail that never forms a clean 5-streak). The fail EMA is tuned so a
# clean rejection streak from a saturated score stays at or above the floor
# through the 4th fail (0.75^4 ~= 0.32 >= 0.2) and the streak branch governs
# the lock on the 5th; the floor only bites when erosion drags trust under it.
# NOTE: earlier constants used α_fail=0.6 plus an extra x0.5 penalty, giving a
# per-fail factor of 0.2, so the floor tripped on the 2nd fail and the
# 5-streak branch was dead code. See tests/test_trust_decay_and_chained_nonce.py.
TRUST_INITIAL = 1.0
TRUST_ALPHA_PASS = 0.3   # pass moves trust 30 % toward 1.0
TRUST_ALPHA_FAIL = 0.25  # fail moves trust 25 % toward 0.0 (per-fail factor 0.75)
TRUST_FAIL_STREAK_LOCK = 5
TRUST_FLOOR = 0.2        # secondary catch for gradual erosion (see note above)
TRUST_LOCK_DURATION_S = 300.0  # 5 minutes hard lockout once tripped
# M5: relying-party freshness. If no verdict arrives within this window the
# session is treated as stale and the relying party fails closed, so a host
# that suppresses verdicts cannot keep a hijacked session alive. A few times
# the re-authentication cadence (seconds).
TRUST_FRESHNESS_DEADLINE_S = 30.0


class _TrustState:
    """Mutable per-user trust state. Default = fresh, trusted, no lock."""

    __slots__ = ("trust_score", "fail_streak", "locked_until", "last_update",
                 "last_verdict_at")

    def __init__(self) -> None:
        self.trust_score: float = TRUST_INITIAL
        self.fail_streak: int = 0
        self.locked_until: float = 0.0
        self.last_update: float = time.time()
        # M5: epoch of the last verdict actually received from the enclave;
        # 0.0 until the first one. Drives relying-party fail-closed freshness.
        self.last_verdict_at: float = 0.0


_trust: dict[str, _TrustState] = {}


def _get_trust(user_id: str) -> _TrustState:
    s = _trust.get(user_id)
    if s is None:
        s = _TrustState()
        _trust[user_id] = s
    return s


def _is_locked(user_id: str) -> tuple[bool, float]:
    """Returns (locked, seconds_until_unlock)."""
    s = _get_trust(user_id)
    now = time.time()
    if s.locked_until > now:
        return True, s.locked_until - now
    return False, 0.0


def _session_fresh(user_id: str, now: float | None = None) -> tuple[bool, float]:
    """M5: is the session backed by a recent verdict? Returns (fresh, age_s).

    A session is fresh only if a verdict has actually been received within
    TRUST_FRESHNESS_DEADLINE_S. A session that has never produced a verdict, or
    whose verdicts have stopped arriving (suppressed by an untrusted host or
    the network), is not fresh, so the relying party fails closed rather than
    leaving a hijacked session alive on the strength of a stale ``pass``.
    """
    s = _get_trust(user_id)
    now = time.time() if now is None else now
    if s.last_verdict_at <= 0.0:
        return False, float("inf")
    age = now - s.last_verdict_at
    return age <= TRUST_FRESHNESS_DEADLINE_S, age


def _update_trust(user_id: str, passed: bool) -> _TrustState:
    """Apply pass/fail update to the user's trust state."""
    s = _get_trust(user_id)
    if passed:
        s.trust_score = (1.0 - TRUST_ALPHA_PASS) * s.trust_score + TRUST_ALPHA_PASS * 1.0
        s.fail_streak = 0
    else:
        s.trust_score = (1.0 - TRUST_ALPHA_FAIL) * s.trust_score
        s.fail_streak += 1
        if (s.fail_streak >= TRUST_FAIL_STREAK_LOCK
                or s.trust_score < TRUST_FLOOR):
            s.locked_until = time.time() + TRUST_LOCK_DURATION_S
    now = time.time()
    s.last_update = now
    s.last_verdict_at = now
    return s


class AuthResponse(BaseModel):
    passed: bool
    # None on the enclave masked path: the worker returns verdict only,
    # so the host never sees a plaintext (or masked) Dist² to report.
    distance_squared: float | None = None
    timings: StageTimings


def _resolve_config_path() -> Path:
    return Path(os.environ.get("FHE_FIDO_CONFIG", "configs/default.yaml"))


def _try_init_mobile_engine() -> None:
    """Hot-load the BB-MAS tablet keystroke + accel encoders if present.

    The mobile path is optional: if any of the four artifact files
    (keystroke .pt, accel .pt, keystroke scaler .pkl, accel scaler
    .pkl) are missing, the engine stays None and /enroll/mobile +
    /authenticate/mobile return 503 with a clear error. This keeps
    backward compatibility on hosts that never trained the mobile
    models.
    """
    global _mobile_engine, _mobile_threshold, _mobile_threshold_3

    # Prefer an N-modal `modalities` list from the deploy config's mobile
    # block; fall back to the historical 2-modal keystroke+accel path.
    mobile_cfg: dict | None = None
    try:
        cfg = yaml.safe_load(_resolve_config_path().read_text())
        mobile_cfg = (cfg.get("enclave") or {}).get("mobile")
    except Exception:  # noqa: BLE001
        mobile_cfg = None

    if mobile_cfg and mobile_cfg.get("modalities"):
        # Dual-template equal-weight guard (touch-zeroed 3-modal fallback).
        #
        # The passive/continuous 3-modal route reuses tau3 -- the "drop_touch"
        # operating point -- as its threshold. That reuse is ONLY correct when
        # EVERY mobile fusion weight is equal: the touch-zeroed equal-weight
        # fusion is geometrically identical to drop_touch precisely because the
        # common weight cancels in the L2 renorm. With unequal weights tau3 would
        # silently be the wrong threshold for the 3-modal template, so refuse to
        # boot the dual-template path rather than build a 3-modal template
        # against a mismatched threshold. Fires before any 3-modal template is
        # built (startup), for both the enclave and host-fallback backends, and
        # only when touch is a configured modality (the 2-modal legacy path with
        # unequal keystroke/accel weights has no touch and is unaffected).
        _mods = mobile_cfg["modalities"]
        if any(m.get("name") == "touch" for m in _mods):
            _w = [float(m["weight"]) for m in _mods]
            if any(abs(w - _w[0]) > 1e-9 for w in _w):
                _tau3 = mobile_cfg.get("threshold_3", _mobile_threshold_3)
                raise ValueError(
                    "mobile dual-template (touch-zeroed 3-modal) fallback "
                    "requires ALL mobile fusion weights to be EQUAL: tau3 "
                    f"(threshold_3={_tau3}) is the drop_touch operating point and "
                    "matches the touch-zeroed equal-weight geometry only when the "
                    "common fusion weight cancels in the L2 renorm. Configured "
                    "weights are unequal: "
                    + repr({m.get("name"): float(m["weight"]) for m in _mods})
                    + ". Use equal fusion weights, drop the touch modality, or "
                    "recompute a dedicated touch-zeroed 3-modal threshold."
                )
        try:
            thr = float(mobile_cfg.get("threshold", _mobile_threshold))
            _mobile_engine = MobileBiometricEngine.from_mobile_config(
                mobile_cfg, device="cpu", threshold=thr,
            )
            _mobile_threshold = thr
            # Touch-zeroed 3-modal fallback operating point. Config wins over the
            # module default unless the operator pinned it via
            # BBMAS_MOBILE_THRESHOLD3_SQUARED (env wins).
            if _mobile_threshold3_sq_env is None and mobile_cfg.get("threshold_3") is not None:
                _mobile_threshold_3 = float(mobile_cfg["threshold_3"])
            print(
                f"[mobile_engine] enabled N-modal {_mobile_engine.modalities} "
                f"threshold={_mobile_engine.threshold} "
                f"threshold_3={_mobile_threshold_3} "
                f"weights={_mobile_engine.weights} "
                f"fused_dim={_mobile_engine.fused_dim}"
            )
            return
        except Exception as e:  # noqa: BLE001
            print(
                f"[mobile_engine] N-modal init failed ({type(e).__name__}: {e}); "
                f"falling back to 2-modal keystroke+accel."
            )

    ks_ckpt = Path("models/bbmas_tablet_keystroke_s0/best_model.pt")
    accel_ckpt = Path("models/bbmas_tablet_accel_s0/best_model.pt")
    ks_scaler = Path("models/bbmas_tablet_keystroke_s0/scaler.pkl")
    accel_scaler = Path("models/bbmas_tablet_accel_s0/scaler.pkl")
    paths = [ks_ckpt, accel_ckpt, ks_scaler, accel_scaler]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        print(
            f"[mobile_engine] disabled: missing artifacts {missing}. "
            f"Run 'python -m scripts.export_bbmas_tablet_scalers' to "
            f"build the scalers; train the .pt checkpoints via "
            f"scripts/run_bbmas_tablet_4modal_train.sh."
        )
        _mobile_engine = None
        return
    try:
        _mobile_engine = MobileBiometricEngine(
            keystroke_ckpt=ks_ckpt,
            accel_ckpt=accel_ckpt,
            keystroke_scaler=ks_scaler,
            accel_scaler=accel_scaler,
            device="cpu",
            threshold=_mobile_threshold,
        )
        print(
            f"[mobile_engine] enabled with threshold={_mobile_engine.threshold} "
            f"(ks_weight={_mobile_engine.keystroke_weight}, "
            f"accel_weight={_mobile_engine.accel_weight})"
        )
    except Exception as e:  # noqa: BLE001
        print(f"[mobile_engine] failed to initialize: {type(e).__name__}: {e}")
        _mobile_engine = None


@app.on_event("startup")
def startup() -> None:
    global _engine, _server, _judge, _threshold_source
    global _enclave_client, _enclave_threshold
    global _fhe_poly_degree, _fhe_scale_bits
    global _mrenclave_hex, _mrsigner_hex, _fido_pubkey_b64
    global _mobile_in_enclave, _demo_threshold_squared, _mobile_enclave_modalities

    config_path = _resolve_config_path()
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    _fhe_poly_degree = int(cfg["fhe"]["poly_degree"])
    _fhe_scale_bits = int(cfg["fhe"]["scale_bits"])

    fhe_mode = cfg["fhe"].get("mode", "local")
    use_worker = bool(cfg.get("enclave", {}).get("use_worker", False))

    if use_worker:
        # Enclave worker path: ONNX inference + CKKS encrypt + CKKS
        # decrypt + threshold judge all run inside a Gramine-SGX
        # worker process. This process holds none of the secret
        # material -- it only proxies between the browser and the
        # enclave + RP server.
        if fhe_mode != "remote":
            raise RuntimeError(
                "enclave.use_worker=true requires fhe.mode=remote; "
                "in-process FHEServer is not supported with the worker."
            )
        worker_addr = cfg["enclave"].get("worker_addr", "127.0.0.1:17000")
        _enclave_client = EnclaveClient(addr=worker_addr)
        # Make sure the worker is responsive before binding the server.
        worker_health = _enclave_client.health()
        _enclave_threshold = float(worker_health.get("threshold", 0.0))
        _threshold_source = (
            f"enclave_worker:{worker_health.get('threshold_source', 'unknown')}"
        )

        remote_url = cfg["fhe"]["remote_url"]
        # Distance-oracle defense: push τ² to VM 2 so it
        # can mask both Dist² and τ with a fresh per-cycle r_n. None
        # disables noise injection (legacy plain-ct flow).
        threshold_override = cfg["enclave"].get("threshold_override_squared")
        # Operator override (no enclave rebuild; deploy.yaml is hash-pinned).
        _env_tau2 = os.environ.get("BBMAS_THRESHOLD_SQUARED")
        if _env_tau2:
            threshold_override = float(_env_tau2)
        if threshold_override is None:
            # Default: derive τ² from the worker-reported threshold so
            # noise injection is on by default when the worker is in use.
            threshold_override = float(_enclave_threshold) ** 2
        # The transparent demo recomputes accept/confidence at this τ² so it
        # tracks the production operating point even though the enclave's
        # internal (deploy.yaml) judge threshold is fixed until a rebuild.
        _demo_threshold_squared = float(threshold_override)
        # FW-mobile: when the worker serves the fused mobile encoder, VM 2 must
        # fold the N*embedding_dim fused distance. The fold width is derived
        # from the worker's reported modality count so a 2-modal deploy folds
        # 256 and a 4-modal deploy folds 512, each matching the enclave's own
        # rotation-key set. A wider fold also sums a narrower fused ciphertext
        # correctly (the high slots are zero). Falls back to _MOBILE_FUSED_DIM
        # if a legacy worker reports no modality list.
        _mobile_in_enclave = bool(worker_health.get("mobile_enabled", False))
        _mobile_enclave_modalities = list(
            worker_health.get("mobile_modalities") or []
        )
        remote_embedding_dim = int(cfg["model"]["embedding_dim"])
        if _mobile_in_enclave:
            n_mod = len(_mobile_enclave_modalities)
            fused_dim = (
                remote_embedding_dim * n_mod if n_mod else _MOBILE_FUSED_DIM
            )
            remote_embedding_dim = max(remote_embedding_dim, fused_dim)
        _server = EnclaveBackedRemoteFHEServer(
            enclave_client=_enclave_client, remote_url=remote_url,
            threshold_squared=float(threshold_override),
            embedding_dim=remote_embedding_dim,
        )
        # _engine and _judge intentionally stay None: their work
        # happens in the enclave worker now.
        _engine = None
        _judge = None

        # A1 fail-safe (2026-07-03): verdict-only 2PC is the production default.
        # An enclave-backed deployment with secure-compare OFF is running the
        # legacy single-mask compare path (C1-vulnerable: an in-enclave side
        # channel can recover the exact match margin). The masked path is
        # test-only; refuse to run it silently in production and warn loudly.
        # Local/test plaintext servers take the legacy in-process branch below
        # and are never EnclaveBacked, so they never trip this guard.
        if not _secure_compare_enabled:
            print(
                "\n**** SECURITY WARNING: BBMAS_SECURE_COMPARE is not set ****\n"
                "  This enclave-backed server is running the LEGACY single-mask\n"
                "  compare path, which is C1-vulnerable (an in-enclave side\n"
                "  channel can recover the exact match margin). The verdict-only\n"
                "  two-party comparison is the intended production default and\n"
                "  the masked path is test-only. Set BBMAS_SECURE_COMPARE=1.\n"
                "***********************************************************\n",
                flush=True,
            )

        # Populate DCAP-lite attestation cache. MRENCLAVE comes from
        # the signed gramine.sig file; FIDO pubkey from the worker.
        import base64 as _b64_attest
        _mrenclave_hex, _mrsigner_hex = _extract_mrenclave_from_sigstruct()
        try:
            _fido_pubkey_b64 = _b64_attest.b64encode(
                _enclave_client.get_fido_pubkey()
            ).decode()
        except Exception:  # noqa: BLE001
            _fido_pubkey_b64 = ""
        # Mobile path lives in this uvicorn process regardless of the
        # PC enclave-worker decision. Try to hot-load it here so the
        # enclave-worker deployment still gets /authenticate/mobile.
        _try_init_mobile_engine()
        return

    # ---- Legacy in-process path (no enclave worker) ----

    model_path = Path(cfg["enclave"]["model_path"])
    if not model_path.exists():
        raise RuntimeError(
            f"ONNX model not found at {model_path}. "
            "Run 'python -m scripts.export_for_deploy --config <yaml> --checkpoint <pt>' first."
        )

    scaler_bundle_path = cfg["enclave"].get("scaler_bundle_path")
    scaler_bundle_path = Path(scaler_bundle_path) if scaler_bundle_path else None

    _engine = EnclaveEngine(
        model_path=model_path,
        embedding_dim=cfg["model"]["embedding_dim"],
        scaler_bundle_path=scaler_bundle_path,
        sequence_length=cfg["data"].get("sequence_length"),
    )
    keys_dir = cfg["fhe"].get("keys_dir")
    if fhe_mode == "remote":
        remote_url = cfg["fhe"]["remote_url"]
        _server = RemoteFHEServer.from_local_context(
            remote_url=remote_url,
            poly_degree=cfg["fhe"]["poly_degree"],
            scale_bits=cfg["fhe"]["scale_bits"],
            security_level=cfg["fhe"]["security_level"],
            keys_dir=keys_dir,
        )
    else:
        _server = FHEServer(
            poly_degree=cfg["fhe"]["poly_degree"],
            scale_bits=cfg["fhe"]["scale_bits"],
            security_level=cfg["fhe"]["security_level"],
        )

    threshold_override = cfg["enclave"].get("threshold_override_squared")
    metrics_path = cfg["enclave"].get("metrics_path")
    if threshold_override is not None:
        _judge = ThresholdJudge(ctx=_server.ctx, threshold=float(threshold_override))
        _threshold_source = "config:threshold_override_squared"
    elif metrics_path and Path(metrics_path).exists():
        _judge = ThresholdJudge.from_metrics_file(
            ctx=_server.ctx, metrics_path=metrics_path,
        )
        _threshold_source = f"metrics:{metrics_path}"
    else:
        _judge = ThresholdJudge(
            ctx=_server.ctx, threshold=cfg["enclave"]["threshold_init"],
        )
        _threshold_source = "config:threshold_init"
    _enclave_threshold = float(_judge.threshold)
    # Also init the mobile path on the legacy in-process branch so
    # local dev / smoke tests get /enroll/mobile + /authenticate/mobile.
    _try_init_mobile_engine()


@app.post("/enroll", status_code=201)
def enroll(req: EnrollRequest) -> dict[str, str]:
    """Enroll a user: compute embedding, encrypt, and push to RP server."""
    if _server is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    raw = np.array(req.keystrokes, dtype=np.float32)

    # Refuse a degenerate enrollment (single-key mash, pasted/constant
    # timing, too few events) before it becomes a junk template.
    try:
        assert_enrollment_quality(raw)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if _enclave_client is not None:
        # Worker path: ONNX + encrypt happen inside the enclave; we
        # just shuffle bytes onward to the RP server.
        ct_bytes, _ = _enclave_client.embed_and_encrypt(raw)
        assert isinstance(_server, EnclaveBackedRemoteFHEServer)
        _server.push_template_bytes(req.user_id, ct_bytes)
    else:
        if _engine is None:
            raise HTTPException(status_code=503, detail="Engine not initialized")
        embedding = _engine.compute_embedding(raw)
        _server.enroll_user(req.user_id, embedding.astype(np.float64))

    return {"status": "enrolled", "user_id": req.user_id}


# ----- FR-3 Trivium-BTF: compact payload authenticate -----
#
# Browser flow when this path is used:
#   1. compute 128-dim embedding locally (browser-side ONNX, Phase C
#      wiring; for now the demo client can call /encrypt/quantise-test
#      to mimic the flow with synthetic data)
#   2. quantise to 12-bit packed, 192 bytes
#   3. Trivium-encrypt with the per-enrolment key + fresh IV
#   4. POST {user_id, trivium_ct_b64, trivium_iv_hex, trivium_key_hex}
#      to /authenticate/trivium
#   5. server forwards (ct, key, iv) to enclave's
#      trivium_recover_and_encrypt op, gets back CKKS ct, continues
#      via the existing distance compute + decrypt-and-judge pipeline


class TriviumAuthRequest(BaseModel):
    user_id: str
    trivium_ct_b64: str
    trivium_iv_hex: str
    # M3 Phase-C: omitted when the user has a sealed per-user key (the host
    # never sees the key). Present only on the legacy per-request-key path.
    trivium_key_hex: str | None = None
    nonce_hex: str | None = None


class TriviumProvisionRequest(BaseModel):
    user_id: str
    client_pubkey_der_b64: str


class TriviumAuthResponse(BaseModel):
    passed: bool
    distance_squared: float | None
    payload_bytes: int
    timings: StageTimings


@app.post("/authenticate/trivium", response_model=TriviumAuthResponse)
def authenticate_trivium(req: TriviumAuthRequest) -> TriviumAuthResponse:
    """FR-3 demo: compact-payload authenticate via enclave Trivium decrypt.

    Goal of this endpoint is end-to-end demonstrability of the
    bandwidth saving and the latency cost on real hardware. The
    enclave receives the 192-byte Trivium ciphertext, classically
    decrypts inside SGX, dequantises, and re-encrypts to CKKS. The
    rest of the pipeline (compute_distance_bytes, decrypt_and_judge
    [_masked]) is unchanged from /authenticate.
    """
    if _server is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    if not _is_enrolled(req.user_id):
        raise HTTPException(status_code=404, detail=f"User '{req.user_id}' not enrolled")
    if _enclave_client is None:
        raise HTTPException(
            status_code=503,
            detail="Trivium path requires enclave worker (cfg.enclave.use_worker=true)",
        )
    assert isinstance(_server, EnclaveBackedRemoteFHEServer)

    locked, secs_remaining = _is_locked(req.user_id)
    if locked:
        raise HTTPException(
            status_code=423,
            detail=(
                f"user {req.user_id!r} locked; retry in {secs_remaining:.0f} s"
            ),
        )

    import base64 as _b64
    trivium_ct = _b64.b64decode(req.trivium_ct_b64)
    if len(trivium_ct) != 192:
        raise HTTPException(
            status_code=400,
            detail=f"Trivium ct must be 192 bytes (12-bit-quantised 128-dim "
                   f"embedding), got {len(trivium_ct)}",
        )

    t0 = time.perf_counter()
    try:
        ct_live_bytes, enc_timings = _enclave_client.trivium_recover_and_encrypt(
            trivium_ct, key_hex=req.trivium_key_hex, iv_hex=req.trivium_iv_hex,
            user_id=req.user_id,
        )
    except RuntimeError as e:
        # M3 Phase-C: a non-advancing IV (replay/reuse of the sealed per-user
        # Trivium key) is a client error, not a server fault -- map it to 409
        # instead of letting the worker RPC failure surface as a 500.
        msg = str(e)
        if "monotonic" in msg or "reuse" in msg:
            raise HTTPException(
                status_code=409,
                detail="trivium IV rejected: not strictly monotonic "
                       "(replay or reuse of the sealed per-user key)",
            ) from e
        raise
    t_after_encrypt = time.perf_counter()

    if _secure_compare_enabled:
        # Solution 2 (C1 fix): blinded distance + 2-party secure comparison; only
        # the verdict bit leaks. The FIDO signature (unused on this path) is
        # discarded, mirroring the masked path below.
        passed, _sig, _ct_bound = _server.run_secure_compare(
            req.user_id, ct_live_bytes, nonce_hex=req.nonce_hex,
        )
        t_after_distance = t_after_judge = time.perf_counter()
        dist_sq: float | None = None
    else:
        ct_dist_bytes, ct_threshold_bytes = _server.compute_distance_bytes(
            req.user_id, ct_live_bytes,
        )
        t_after_distance = time.perf_counter()

        if ct_threshold_bytes is not None:
            verdict, _sig = _enclave_client.decrypt_and_judge_masked(
                ct_dist_bytes, ct_threshold_bytes, nonce_hex=req.nonce_hex,
            )
        else:
            verdict, _sig = _enclave_client.decrypt_and_judge(
                ct_dist_bytes, nonce_hex=req.nonce_hex,
            )
        t_after_judge = time.perf_counter()
        passed = bool(verdict["passed"])
        if "distance_squared" in verdict:
            dist_sq = float(verdict["distance_squared"])
        else:
            dist_sq = None  # masked path -- host doesn't see real Dist²

    _update_trust(req.user_id, passed)
    # FR-9 EMA template update on pass, mirroring /authenticate (2026-07-03).
    # The transcipher path recovers a fresh ct_live inside the enclave, so the
    # same encrypted-domain drift tracking applies here; without this the 392 B
    # transcipher path (contribution 2) silently skipped the refresh the
    # Authentication Cycle describes. Best-effort: never fail the auth on it.
    if passed and isinstance(_server, EnclaveBackedRemoteFHEServer):
        try:
            _server.update_template_bytes(req.user_id, ct_live_bytes)
        except Exception:  # noqa: BLE001
            pass  # template drift is best-effort; never fail the auth

    return TriviumAuthResponse(
        passed=passed,
        distance_squared=dist_sq,
        payload_bytes=len(trivium_ct),
        timings=StageTimings(
            # Trivium decrypt + dequantise + CKKS encrypt all happen
            # in the enclave as one op. Bin them into the existing
            # StageTimings shape so the response matches /authenticate.
            onnx_inference_ms=0.0,  # no ONNX -- embedding came from client
            ckks_encrypt_ms=float(enc_timings.get("encrypt_ms", 0.0))
                             + float(enc_timings.get("trivium_decrypt_ms", 0.0))
                             + float(enc_timings.get("dequantise_ms", 0.0)),
            fhe_distance_ms=(t_after_distance - t_after_encrypt) * 1000.0,
            threshold_judge_ms=(t_after_judge - t_after_distance) * 1000.0,
            total_ms=(t_after_judge - t0) * 1000.0,
        ),
    )


@app.post("/enroll/trivium")
def provision_trivium(req: TriviumProvisionRequest) -> dict[str, Any]:
    """M3 Phase-C: provision a sealed per-user Trivium key.

    The client sends its ephemeral P-256 public key; the enclave generates and
    seals a per-user Trivium key (MRSIGNER mount) and returns it ECIES-wrapped.
    This host never sees the key in clear -- it only relays the wrapped blob.
    Subsequent /authenticate/trivium calls then carry the ciphertext + a
    monotonic IV and no key.
    """
    if _enclave_client is None:
        raise HTTPException(status_code=503, detail="enclave worker not configured")
    resp = _enclave_client.provision_trivium_key(
        req.user_id, req.client_pubkey_der_b64,
    )
    return {
        "user_id": req.user_id,
        "enclave_eph_pubkey_der_b64": resp["enclave_eph_pubkey_der_b64"],
        "nonce_b64": resp["nonce_b64"],
        "wrapped_key_b64": resp["wrapped_key_b64"],
    }


@app.post("/authenticate", response_model=AuthResponse)
def authenticate(req: AuthRequest) -> AuthResponse:
    """Authenticate: embedding -> encrypt -> RP distance² -> decrypt + judge."""
    if _server is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    if not _is_enrolled(req.user_id):
        raise HTTPException(status_code=404, detail=f"User '{req.user_id}' not enrolled")

    # FR-8: hard-fail before doing any cryptographic work when the user
    # is locked out from too many consecutive failed authenticates.
    locked, secs_remaining = _is_locked(req.user_id)
    if locked:
        raise HTTPException(
            status_code=423,
            detail=(
                f"user {req.user_id!r} locked: trust decayed below floor "
                f"or {TRUST_FAIL_STREAK_LOCK} consecutive fails; "
                f"retry in {secs_remaining:.0f} s"
            ),
        )

    raw = np.array(req.keystrokes, dtype=np.float32)

    if _enclave_client is not None:
        # ----- enclave worker path -----
        assert isinstance(_server, EnclaveBackedRemoteFHEServer)

        t0 = time.perf_counter()
        ct_live_bytes, embed_enc_timings = _enclave_client.embed_and_encrypt(raw)
        t_after_encrypt = time.perf_counter()

        if _secure_compare_enabled:
            # Solution 2 (C1 fix): blinded distance + 2-party secure comparison;
            # the enclave decrypts only a uniform blinded share and the parties
            # jointly learn ONLY the verdict bit. /authenticate carries no nonce,
            # so the verdict is unsigned here.
            passed_v, _sig, _ct_bound = _server.run_secure_compare(
                req.user_id, ct_live_bytes, nonce_hex=None,
            )
            t_after_distance = t_after_judge = time.perf_counter()
            dist_sq: float | None = None
            # review #36: split the blinded-distance round-trip from the 2PC relay
            _dist_ms = float(getattr(_server, "last_distance_ms", 0.0) or 0.0)
            _sc_ms = float(getattr(_server, "last_secure_compare_ms", 0.0) or 0.0)
        else:
            ct_dist_bytes, ct_threshold_bytes = _server.compute_distance_bytes(
                req.user_id, ct_live_bytes,
            )
            t_after_distance = time.perf_counter()

            # decrypt_and_judge now returns (header, sig_bytes); legacy
            # /authenticate doesn't take a nonce so signature is empty.
            # Distance-oracle defense: when VM 2 noise injection
            # is on, ct_dist is (Dist² + r_n) and ct_threshold_bytes carries
            # (τ + r_n). The enclave decrypts both and compares masked
            # values, so it never sees the real Dist² in plain.
            if ct_threshold_bytes is not None:
                verdict, _sig = _enclave_client.decrypt_and_judge_masked(
                    ct_dist_bytes, ct_threshold_bytes,
                )
            else:
                verdict, _sig = _enclave_client.decrypt_and_judge(ct_dist_bytes)
            t_after_judge = time.perf_counter()
            # Masked path doesn't expose the real Dist² to the host process;
            # verdict-only, so distance_squared stays None unless the unmasked
            # judge returned it.
            if "distance_squared" in verdict:
                dist_sq = float(verdict["distance_squared"])
            else:
                dist_sq = None
            passed_v = bool(verdict["passed"])
            _dist_ms = (t_after_distance - t_after_encrypt) * 1000.0
            _sc_ms = 0.0

        timings = StageTimings(
            onnx_inference_ms=float(embed_enc_timings.get("inference_ms", 0.0)),
            ckks_encrypt_ms=float(embed_enc_timings.get("encrypt_ms", 0.0)),
            fhe_distance_ms=_dist_ms,
            threshold_judge_ms=(t_after_judge - t_after_distance) * 1000.0,
            secure_compare_ms=_sc_ms,
            total_ms=(t_after_judge - t0) * 1000.0,
        )
        _update_trust(req.user_id, passed_v)  # FR-8 trust EMA
        # FR-9 EMA template update on pass.
        if passed_v and isinstance(_server, EnclaveBackedRemoteFHEServer):
            try:
                _server.update_template_bytes(req.user_id, ct_live_bytes)
            except Exception:  # noqa: BLE001
                pass  # template drift is best-effort; never fail the auth
        return AuthResponse(
            passed=passed_v,
            distance_squared=dist_sq,
            timings=timings,
        )

    # ----- legacy in-process path -----
    if _engine is None or _judge is None:
        raise HTTPException(status_code=503, detail="Engine or judge not initialized")
    assert isinstance(_server, (RemoteFHEServer, FHEServer))

    t0 = time.perf_counter()
    live_embedding = _engine.compute_embedding(raw)
    t_after_inference = time.perf_counter()

    ct_live = _server.ctx.encrypt(live_embedding.astype(np.float64))
    t_after_encrypt = time.perf_counter()

    ct_dist = _server.compute_distance(req.user_id, ct_live)
    t_after_distance = time.perf_counter()

    result = _judge.judge(ct_dist)
    t_after_judge = time.perf_counter()

    timings = StageTimings(
        onnx_inference_ms=(t_after_inference - t0) * 1000.0,
        ckks_encrypt_ms=(t_after_encrypt - t_after_inference) * 1000.0,
        fhe_distance_ms=(t_after_distance - t_after_encrypt) * 1000.0,
        threshold_judge_ms=(t_after_judge - t_after_distance) * 1000.0,
        total_ms=(t_after_judge - t0) * 1000.0,
    )

    _update_trust(req.user_id, bool(result.passed))  # FR-8 trust EMA
    return AuthResponse(
        passed=result.passed,
        distance_squared=result.distance_squared,
        timings=timings,
    )


class DemoVerifyResponse(BaseModel):
    accepted: bool
    user_id: str
    transparent: bool = False
    distance_squared: float | None = None
    threshold: float | None = None
    margin: float | None = None
    confidence: float | None = None


def _one_shot_keystroke_verdict(user_id: str, raw: np.ndarray) -> bool:
    """Compute a single accept/reject verdict with NO state mutation.

    Mirrors /authenticate's verdict computation (enclave or legacy
    backend) but touches neither the FR-8 trust EMA, the lockout, nor
    the FR-9 template. Used by the demo impostor test so probing a
    user's template repeatedly can't lock the legitimate session.
    """
    if _enclave_client is not None:
        assert isinstance(_server, EnclaveBackedRemoteFHEServer)
        ct_live_bytes, _ = _enclave_client.embed_and_encrypt(raw)
        if _secure_compare_enabled:
            # Solution 2 (C1 fix): stateless verdict via the secure comparison.
            passed, _sig, _ct_bound = _server.run_secure_compare(
                user_id, ct_live_bytes, nonce_hex=None,
            )
            return passed
        ct_dist_bytes, ct_threshold_bytes = _server.compute_distance_bytes(
            user_id, ct_live_bytes,
        )
        if ct_threshold_bytes is not None:
            verdict, _sig = _enclave_client.decrypt_and_judge_masked(
                ct_dist_bytes, ct_threshold_bytes,
            )
        else:
            verdict, _sig = _enclave_client.decrypt_and_judge(ct_dist_bytes)
        return bool(verdict["passed"])

    if _engine is None or _judge is None:
        raise HTTPException(status_code=503, detail="Engine or judge not initialized")
    assert isinstance(_server, (RemoteFHEServer, FHEServer))
    live_embedding = _engine.compute_embedding(raw)
    ct_live = _server.ctx.encrypt(live_embedding.astype(np.float64))
    ct_dist = _server.compute_distance(user_id, ct_live)
    return bool(_judge.judge(ct_dist).passed)


def _one_shot_keystroke_distance(user_id: str, raw: np.ndarray) -> tuple[bool, float, float]:
    """Transparent demo: real (passed, distance_squared, threshold).

    Uses the UNMASKED route -- VM 2 skips distance-oracle masking for this request and
    the non-masked enclave judge returns the real Dist^2. Touches no trust
    state. Enclave and legacy backends both supported.
    """
    if _enclave_client is not None:
        assert isinstance(_server, EnclaveBackedRemoteFHEServer)
        ct_live_bytes, _ = _enclave_client.embed_and_encrypt(raw)
        ct_dist_bytes, _ct_threshold = _server.compute_distance_bytes(
            user_id, ct_live_bytes, unmask=True,
        )
        verdict, _sig = _enclave_client.decrypt_and_judge(ct_dist_bytes)
        return (
            bool(verdict["passed"]),
            float(verdict["distance_squared"]),
            float(verdict["threshold"]),
        )
    if _engine is None or _judge is None:
        raise HTTPException(status_code=503, detail="Engine or judge not initialized")
    assert isinstance(_server, (RemoteFHEServer, FHEServer))
    emb = _engine.compute_embedding(raw)
    ct_live = _server.ctx.encrypt(emb.astype(np.float64))
    ct_dist = _server.compute_distance(user_id, ct_live)
    result = _judge.judge(ct_dist)
    return bool(result.passed), float(result.distance_squared), float(_judge.threshold)


@app.post("/authenticate/demo", response_model=DemoVerifyResponse)
def authenticate_demo(req: AuthRequest) -> DemoVerifyResponse:
    """Stateless impostor test for the demo UI (spec demo only).

    Runs the same encode -> blind distance -> judge pipeline as
    /authenticate and returns just the accept/reject verdict, WITHOUT
    advancing trust, lockout, or the template. Lets the user (or a
    second person) try a different typing rhythm against an enrolled
    template and watch it get rejected, without locking the account.
    """
    if _server is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    if not _is_enrolled(req.user_id):
        raise HTTPException(
            status_code=404, detail=f"User '{req.user_id}' not enrolled"
        )
    raw = np.array(req.keystrokes, dtype=np.float32)
    if _transparent_demo_enabled:
        _accepted, dist_sq, enclave_tau2 = _one_shot_keystroke_distance(req.user_id, raw)
        # Decide at the host-configured τ² when an override is set, so the
        # demo tracks the production operating point without an enclave
        # rebuild (the enclave's internal judge threshold is fixed).
        tau2 = _demo_threshold_squared if _demo_threshold_squared is not None else enclave_tau2
        return DemoVerifyResponse(
            accepted=dist_sq < tau2,
            user_id=req.user_id,
            transparent=True,
            distance_squared=dist_sq,
            threshold=tau2,
            margin=tau2 - dist_sq,
            confidence=match_confidence(dist_sq, tau2),
        )
    accepted = _one_shot_keystroke_verdict(req.user_id, raw)
    return DemoVerifyResponse(accepted=accepted, user_id=req.user_id, transparent=False)


# ----- BB-MAS tablet mobile path: keystroke + accel concat fusion -----
#
# Two backends, decided at startup:
#   - Enclave path (_mobile_in_enclave): fused embed + CKKS encrypt run
#     inside the Gramine-SGX worker, VM 2 computes the masked 256-d
#     distance blind, the enclave judges in the masked domain. FR-4 /
#     NFR-6 hold for the mobile path here.
#   - Legacy host-process fallback (_mobile_engine): plaintext
#     score-level fusion in this uvicorn process; kept for hosts
#     without the enclave worker and for accuracy runs. FR-4 / NFR-6
#     are NOT satisfied there -- see src/server/mobile_engine.py.
# The endpoints return 503 when neither backend is available so a
# misconfigured deployment surfaces loudly instead of silently 404-ing.


def _mobile_enclave_ready() -> bool:
    return (
        _mobile_in_enclave
        and _enclave_client is not None
        and isinstance(_server, EnclaveBackedRemoteFHEServer)
    )


def _mobile_feature_dict(req: MobileEnrollRequest | MobileAuthRequest) -> dict:
    """Assemble the {modality: features} dict the configured engine needs.

    keystroke + accel are always required; touch/gyro are required only when
    the deployed engine (``_mobile_engine.modalities``) includes them. Raises
    HTTP 400 on a missing/empty required modality.
    """
    field = {
        "keystroke": req.keystroke_features,
        "accel": req.accel_features,
        "touch": getattr(req, "touch_features", None),
        "gyro": getattr(req, "gyro_features", None),
    }
    # On the enclave path _mobile_engine can be None, so take the required
    # modality list from what the worker reported (STEP 5); fall back to the
    # host engine, then to the historical keystroke+accel pair.
    if _mobile_enclave_ready() and _mobile_enclave_modalities:
        names = _mobile_enclave_modalities
    elif _mobile_engine is not None:
        names = _mobile_engine.modalities
    else:
        names = ["keystroke", "accel"]
    feats: dict = {}
    for name in names:
        raw = field.get(name)
        if not raw:
            raise HTTPException(
                status_code=400,
                detail=f"{name}_features must not be empty for configured modality {name!r}",
            )
        feats[name] = np.array(raw, dtype=np.float32)
    return feats


def _mobile3_local_id(user_id: str) -> str:
    """Local-only MobileBiometricEngine template key for the host-fallback
    touch-zeroed 3-modal template. Never leaves this process (the enclave path
    stores the 3-modal template under the ``mobile3::`` VM 2 remote id instead)."""
    return f"__mobile3__::{user_id}"


def _mobile_configured_modalities() -> list[str]:
    """The ordered modality list for the active backend (enclave worker report,
    else host engine, else the historical keystroke+accel pair)."""
    if _mobile_enclave_ready() and _mobile_enclave_modalities:
        return list(_mobile_enclave_modalities)
    if _mobile_engine is not None:
        return list(_mobile_engine.modalities)
    return ["keystroke", "accel"]


def _mobile_feature_dict_verify(req: "MobileAuthRequest") -> tuple[dict, bool]:
    """VERIFY-only feature assembly that ALLOWS touch to be absent.

    Returns ``(feats, touch_present)``. Non-touch configured modalities are
    still required (HTTP 400 on missing/empty). ``touch`` is treated as absent
    when its features are None or empty (passive/continuous probe); it is then
    EXCLUDED from ``feats`` and ``touch_present`` is False, so the caller routes
    to the touch-zeroed 3-modal template. When touch is not a configured
    modality, ``touch_present`` is False and ignored (no 3-modal route exists).
    Enrol keeps using the strict ``_mobile_feature_dict`` (all modalities
    required), so relaxing here never weakens enrolment.
    """
    field = {
        "keystroke": req.keystroke_features,
        "accel": req.accel_features,
        "touch": getattr(req, "touch_features", None),
        "gyro": getattr(req, "gyro_features", None),
    }
    names = _mobile_configured_modalities()
    touch_configured = "touch" in names
    # touch_present drives routing: True -> 4-modal (mobile::) template, False ->
    # touch-zeroed 3-modal (mobile3::) template. The 3-modal route only exists
    # when touch is a configured modality, so a deploy without touch (2-modal
    # legacy / keystroke+accel) always stays on the primary path.
    touch_present = (not touch_configured) or bool(field.get("touch"))
    feats: dict = {}
    for name in names:
        if name == "touch" and not touch_present:
            continue  # passive probe: 3-modal route zeroes the touch block
        raw = field.get(name)
        if not raw:
            raise HTTPException(
                status_code=400,
                detail=f"{name}_features must not be empty for configured modality {name!r}",
            )
        feats[name] = np.array(raw, dtype=np.float32)
    return feats, touch_present


@app.post("/enroll/mobile", status_code=201, response_model=MobileEnrollResponse)
def enroll_mobile(req: MobileEnrollRequest) -> MobileEnrollResponse:
    """Enrol a user on the BB-MAS tablet N-modal fused mobile path."""
    if not req.keystroke_features:
        raise HTTPException(
            status_code=400, detail="keystroke_features must not be empty",
        )
    if not req.accel_features:
        raise HTTPException(
            status_code=400, detail="accel_features must not be empty",
        )
    ks = np.array(req.keystroke_features, dtype=np.float32)

    # Same degenerate-input gate as the keystroke path (the keystroke
    # modality dominates the fused embedding).
    try:
        assert_enrollment_quality(ks)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Enrol requires the full modality set (incl. touch) so BOTH the 4-modal
    # template and the touch-zeroed 3-modal fallback template are built from one
    # enrolment. The 3-modal template is only built when touch is a configured
    # modality (i.e. a dual-template deploy).
    touch_configured = "touch" in _mobile_configured_modalities()

    if _mobile_enclave_ready():
        assert isinstance(_server, EnclaveBackedRemoteFHEServer)
        # N-modal enclave path: forward every configured modality's features
        # (keystroke+accel, plus touch/gyro when the enclave fuses them). The
        # worker's fused_embed_and_encrypt now parses an ordered N-array blob.
        try:
            result = _server.enroll_mobile(
                req.user_id, _mobile_feature_dict(req),
                threshold_squared=_mobile_threshold ** 2,
                threshold_squared_3=(
                    _mobile_threshold_3 ** 2 if touch_configured else None
                ),
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        timings = result["timings"]
        return MobileEnrollResponse(
            status="enrolled",
            user_id=req.user_id,
            n_enrol_samples=1,
            fused_embedding_dim=int(timings.get("embedding_dim", _MOBILE_FUSED_DIM)),
            protected=True,
            ciphertext_bytes=int(result["ct_bytes"]),
        )

    if _mobile_engine is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "mobile engine not initialized (missing BB-MAS tablet "
                "checkpoints or scalers; see server startup log)"
            ),
        )
    try:
        result = _mobile_engine.enroll(req.user_id, _mobile_feature_dict(req))
        # Host-fallback dual template: a second touch-zeroed template under a
        # local-only key, mirroring the enclave mobile3:: template.
        if touch_configured:
            _mobile_engine.enroll(
                _mobile3_local_id(req.user_id), _mobile_feature_dict(req),
                zero_modalities=["touch"],
            )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return MobileEnrollResponse(**result)


@app.post("/authenticate/mobile", response_model=MobileAuthResponse)
def authenticate_mobile(req: MobileAuthRequest) -> MobileAuthResponse:
    """Authenticate with BB-MAS tablet keystroke + accel concat fusion."""
    if not req.keystroke_features:
        raise HTTPException(
            status_code=400, detail="keystroke_features must not be empty",
        )
    if not req.accel_features:
        raise HTTPException(
            status_code=400, detail="accel_features must not be empty",
        )
    # FR-8 lockout applies to the mobile path too -- the trust EMA is
    # backend-agnostic.
    locked, secs_remaining = _is_locked(req.user_id)
    if locked:
        raise HTTPException(
            status_code=423,
            detail=(
                f"user {req.user_id!r} locked: trust decayed below floor "
                f"or {TRUST_FAIL_STREAK_LOCK} consecutive fails; "
                f"retry in {secs_remaining:.0f} s"
            ),
        )
    # VERIFY allows touch to be absent (passive/continuous auth): route by touch
    # presence to the 4-modal (mobile::) or touch-zeroed 3-modal (mobile3::)
    # template + threshold. Enrol still requires all modalities.
    feats, touch_present = _mobile_feature_dict_verify(req)

    if _mobile_enclave_ready():
        # N-modal enclave path: forward the present modalities; the enclave
        # zeroes the touch block for the 3-modal route.
        return _authenticate_mobile_enclave(req, feats, touch_present)

    if _mobile_engine is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "mobile engine not initialized (missing BB-MAS tablet "
                "checkpoints or scalers; see server startup log)"
            ),
        )
    try:
        if touch_present or "touch" not in _mobile_engine.modalities:
            result = _mobile_engine.authenticate(req.user_id, feats)
        else:
            # Host-fallback 3-modal route: touch-zeroed probe vs the local-only
            # touch-zeroed template.
            result = _mobile_engine.authenticate(
                _mobile3_local_id(req.user_id), feats, zero_modalities=["touch"],
            )
            result["user_id"] = req.user_id
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail=f"User '{req.user_id}' not enrolled on mobile path",
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _update_trust(req.user_id, bool(result["verdict"]))
    return MobileAuthResponse(**result)


def _authenticate_mobile_enclave(
    req: MobileAuthRequest, feats: dict, touch_present: bool = True,
) -> MobileAuthResponse:
    """Mobile authenticate through the protected pipeline.

    Mirrors the keystroke /authenticate flow: validate the optional
    FIDO2 nonce up front, run fused embed + masked distance + masked
    judge, verify the enclave signature on VM 2 (downgrading the
    verdict on failure), drive the FR-8 trust EMA, and
    integrate the live ciphertext into the template on pass (FR-9).

    ``touch_present`` routes to the 4-modal (mobile::) template when True and
    the touch-zeroed 3-modal (mobile3::) template when False. The selected
    template's ``remote_user_id`` flows through to FIDO verify + FR-9 update, so
    those bind to the template actually used this cycle.
    """
    assert isinstance(_server, EnclaveBackedRemoteFHEServer)

    consumed_nonce: str | None = None
    if req.nonce_hex is not None:
        if not _consume_challenge(req.nonce_hex):
            raise HTTPException(
                status_code=401,
                detail="challenge nonce missing, expired, or already consumed",
            )
        consumed_nonce = req.nonce_hex

    t0 = time.perf_counter()
    try:
        result = _server.authenticate_mobile(
            req.user_id, feats, nonce_hex=consumed_nonce, touch_present=touch_present,
        )
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail=f"User '{req.user_id}' not enrolled on mobile path",
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    t_after_judge = time.perf_counter()

    verdict = result["verdict"]
    passed = bool(verdict["passed"])

    fido_accepted: bool | None = None
    if consumed_nonce is not None:
        try:
            verify_result = _server.fido_verify(
                user_id=result["remote_user_id"],
                nonce_hex=consumed_nonce,
                passed=passed,
                signature_bytes=result["signature"],
                ct_dist_bytes=result["ct_dist_bytes"],
            )
            fido_accepted = bool(verify_result.get("accepted", False))
        except Exception:  # noqa: BLE001
            fido_accepted = False
        # the RP only trusts the verdict after the enclave
        # signature verifies; a failed check downgrades the verdict
        # even when the FHE distance was below threshold.
        if not fido_accepted:
            passed = False

    _update_trust(req.user_id, passed)

    # FR-9: integrate the live ciphertext on a verdict-pass cycle only.
    if passed:
        try:
            _server.update_template_bytes(
                result["remote_user_id"], result["ct_live_bytes"],
            )
        except Exception:  # noqa: BLE001
            pass  # template drift is best-effort; never fail the auth

    embed_timings = result["timings"]
    remote_ms = _server.last_remote_compute_ms
    timings = StageTimings(
        onnx_inference_ms=float(embed_timings.get("inference_ms", 0.0)),
        ckks_encrypt_ms=float(embed_timings.get("encrypt_ms", 0.0)),
        fhe_distance_ms=float(remote_ms) if remote_ms is not None else 0.0,
        threshold_judge_ms=float(verdict.get("judge_ms", 0.0)),
        total_ms=(t_after_judge - t0) * 1000.0,
    )
    return MobileAuthResponse(
        verdict=passed,
        user_id=req.user_id,
        protected=True,
        fido_accepted=fido_accepted,
        timings=timings,
    )


def _one_shot_mobile_distance(
    user_id: str, feats: dict, touch_present: bool = True,
) -> float:
    """Transparent mobile demo: real fused Dist^2, no state mutation.

    The fused N-modal analogue of ``_one_shot_keystroke_distance``. The
    enclave path takes the UNMASKED VM 2 route and the non-masked judge
    to recover the real squared distance; that judge reports the
    enclave's keystroke tau, so the caller re-decides at the mobile
    tau^2 instead. The legacy plaintext engine returns an L2 score, which
    is squared here so both backends compare against the squared mobile
    tau. Touches no trust, lockout, or template.

    ``touch_present`` routes to the 4-modal template + probe (True) or the
    touch-zeroed 3-modal template + probe (False), so the demo Dist^2 matches
    the route the production verify would take for the same input.
    """
    if _mobile_enclave_ready():
        assert isinstance(_server, EnclaveBackedRemoteFHEServer)
        assert _enclave_client is not None
        if touch_present:
            ct_live_bytes, _timings = _enclave_client.fused_embed_and_encrypt(feats)
            remote_id = MOBILE_REMOTE_PREFIX + user_id
        else:
            ct_live_bytes, _timings = _enclave_client.fused_embed_and_encrypt(
                feats, zero_modalities=["touch"],
            )
            remote_id = MOBILE3_REMOTE_PREFIX + user_id
        ct_dist_bytes, _thr = _server.compute_distance_bytes(
            remote_id, ct_live_bytes, unmask=True,
        )
        verdict, _sig = _enclave_client.decrypt_and_judge(ct_dist_bytes)
        return float(verdict["distance_squared"])
    if _mobile_engine is None:
        raise HTTPException(status_code=503, detail="mobile engine not initialized")
    if touch_present or "touch" not in _mobile_engine.modalities:
        result = _mobile_engine.authenticate(user_id, feats)
    else:
        result = _mobile_engine.authenticate(
            _mobile3_local_id(user_id), feats, zero_modalities=["touch"],
        )
    score = float(result["score"])
    return score * score


def _one_shot_mobile_verdict(
    user_id: str, feats: dict, touch_present: bool = True,
) -> bool:
    """Verdict-only mobile demo (transparent demo disabled). Stateless."""
    if _mobile_enclave_ready():
        assert isinstance(_server, EnclaveBackedRemoteFHEServer)
        result = _server.authenticate_mobile(user_id, feats, touch_present=touch_present)
        return bool(result["verdict"]["passed"])
    if _mobile_engine is None:
        raise HTTPException(status_code=503, detail="mobile engine not initialized")
    if touch_present or "touch" not in _mobile_engine.modalities:
        return bool(_mobile_engine.authenticate(user_id, feats)["verdict"])
    return bool(
        _mobile_engine.authenticate(
            _mobile3_local_id(user_id), feats, zero_modalities=["touch"],
        )["verdict"]
    )


@app.post("/authenticate/mobile/demo", response_model=DemoVerifyResponse)
def authenticate_mobile_demo(req: MobileAuthRequest) -> DemoVerifyResponse:
    """Stateless transparent impostor test for the mobile-4modal path.

    The fused keystroke+accel analogue of ``/authenticate/demo``: runs the
    same fused embed -> blind distance pipeline against the enrolled
    mobile template and returns the verdict (plus the real Dist^2 +
    confidence when the transparent demo is enabled), WITHOUT advancing
    trust, lockout, or the template. Judged at the mobile operating point
    (tau^2 = _mobile_threshold^2), not the keystroke tau, so the
    confidence curve tracks the mobile model's threshold.
    """
    if _server is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    if not req.keystroke_features:
        raise HTTPException(
            status_code=400, detail="keystroke_features must not be empty",
        )
    if not req.accel_features:
        raise HTTPException(
            status_code=400, detail="accel_features must not be empty",
        )
    # VERIFY-style routing: allow touch absent -> touch-zeroed 3-modal route.
    feats, touch_present = _mobile_feature_dict_verify(req)

    # Enrolment check against the template the route will actually use.
    if _mobile_enclave_ready() and isinstance(_server, EnclaveBackedRemoteFHEServer):
        enrolled = (
            _server.is_mobile_enrolled(req.user_id) if touch_present
            else _server.is_mobile3_enrolled(req.user_id)
        )
    elif _mobile_engine is not None:
        key = (
            req.user_id
            if (touch_present or "touch" not in _mobile_engine.modalities)
            else _mobile3_local_id(req.user_id)
        )
        enrolled = _mobile_engine.is_enrolled(key)
    else:
        enrolled = False
    if not enrolled:
        raise HTTPException(
            status_code=404,
            detail=f"User '{req.user_id}' not enrolled on mobile path",
        )

    # Judge at the operating point of the selected route: τ₄ with touch, τ₃ when
    # touch is absent (the touch-zeroed 3-modal fallback).
    mobile_tau2 = (_mobile_threshold ** 2) if touch_present else (_mobile_threshold_3 ** 2)
    if _transparent_demo_enabled:
        dist_sq = _one_shot_mobile_distance(req.user_id, feats, touch_present)
        return DemoVerifyResponse(
            accepted=dist_sq < mobile_tau2,
            user_id=req.user_id,
            transparent=True,
            distance_squared=dist_sq,
            threshold=mobile_tau2,
            margin=mobile_tau2 - dist_sq,
            confidence=match_confidence(dist_sq, mobile_tau2),
        )
    accepted = _one_shot_mobile_verdict(req.user_id, feats, touch_present)
    return DemoVerifyResponse(
        accepted=accepted, user_id=req.user_id, transparent=False,
    )


@app.post("/enroll/stream")
def enroll_stream(req: EnrollRequest) -> StreamingResponse:
    """Same pipeline as /enroll but emits per-stage NDJSON events.

    Branches on whether the enclave worker is wired in:
      - worker path: inference + encrypt are a single in-enclave IPC,
        but the stage events are split for UI continuity using the
        worker's reported per-step timings
      - legacy path: inference + encrypt run in this Python process
    """
    if _server is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    if _enclave_client is None and _engine is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    def gen() -> Iterator[str]:
        t0 = time.perf_counter()

        def total_ms() -> float:
            return (time.perf_counter() - t0) * 1000.0

        fhe_mode, fhe_backend = _fhe_topology()
        is_remote = fhe_mode == "remote"
        is_enclave = _enclave_client is not None
        backend_label = "enclave-worker" if is_enclave else (
            "remote" if is_remote else "local"
        )

        yield _event(
            event="start",
            task="enroll",
            user_id=req.user_id,
            n_keystrokes=len(req.keystrokes),
            fhe_mode=fhe_mode,
            fhe_backend=fhe_backend,
            backend=backend_label,
            stages=["inference", "encrypt", "push" if is_remote else "store"],
        )

        raw = np.array(req.keystrokes, dtype=np.float32)

        if is_enclave:
            # ---- enclave worker path ----
            yield _event(
                event="stage",
                name="inference",
                phase="start",
                desc="ONNX inference inside SGX enclave (Gramine)",
            )
            yield _event(
                event="stage",
                name="encrypt",
                phase="start",
                desc=f"CKKS encrypt inside enclave (poly_degree={_fhe_poly_degree}, scale={_fhe_scale_bits} bits)",
            )
            t_ipc = time.perf_counter()
            ct_bytes, worker_timings = _enclave_client.embed_and_encrypt(raw)
            t_after_ipc = time.perf_counter()
            inference_ms = float(worker_timings.get("inference_ms", 0.0))
            encrypt_ms = float(worker_timings.get("encrypt_ms", 0.0))
            ipc_overhead_ms = (t_after_ipc - t_ipc) * 1000.0 - inference_ms - encrypt_ms

            yield _event(
                event="stage",
                name="inference",
                phase="done",
                elapsed_ms=inference_ms,
                total_ms=total_ms(),
                details={
                    "embedding_dim": int(worker_timings.get("embedding_dim", 0)),
                    "embedding_l2": float(worker_timings.get("embedding_l2", 0.0)),
                    "location": "enclave",
                },
            )
            yield _event(
                event="stage",
                name="encrypt",
                phase="done",
                elapsed_ms=encrypt_ms,
                total_ms=total_ms(),
                details={
                    "poly_degree": _fhe_poly_degree,
                    "scale_bits": _fhe_scale_bits,
                    "ipc_overhead_ms": round(max(0.0, ipc_overhead_ms), 3),
                    "ct_bytes": int(worker_timings.get("ct_len", len(ct_bytes))),
                    "location": "enclave",
                },
            )
        else:
            # ---- legacy in-process path ----
            yield _event(
                event="stage",
                name="inference",
                phase="start",
                desc="ONNX inference: keystroke timing features -> embedding vector",
            )
            t1 = time.perf_counter()
            embedding = _engine.compute_embedding(raw)
            yield _event(
                event="stage",
                name="inference",
                phase="done",
                elapsed_ms=(time.perf_counter() - t1) * 1000.0,
                total_ms=total_ms(),
                details={
                    "embedding_dim": int(embedding.size),
                    "embedding_l2": float(np.linalg.norm(embedding)),
                    "location": "host-os",
                },
            )

            yield _event(
                event="stage",
                name="encrypt",
                phase="start",
                desc=f"CKKS encrypt (poly_degree={_fhe_poly_degree}, scale={_fhe_scale_bits} bits)",
            )
            t2 = time.perf_counter()
            if is_remote:
                ct = _server.encrypt_template(embedding.astype(np.float64))
            else:
                ct = _server.ctx.encrypt(embedding.astype(np.float64))
            yield _event(
                event="stage",
                name="encrypt",
                phase="done",
                elapsed_ms=(time.perf_counter() - t2) * 1000.0,
                total_ms=total_ms(),
                details={
                    "poly_degree": _fhe_poly_degree,
                    "scale_bits": _fhe_scale_bits,
                    "location": "host-os",
                },
            )
            ct_bytes = None  # used only on the enclave path

        # 3. Push the ciphertext template to RP server or local store.
        if is_remote:
            yield _event(
                event="stage",
                name="push",
                phase="start",
                desc=f"Serialize + POST ciphertext to {fhe_backend}/enroll",
            )
            t3 = time.perf_counter()
            if is_enclave:
                bytes_pushed = _server.push_template_bytes(req.user_id, ct_bytes)
            else:
                bytes_pushed = _server.push_template(req.user_id, ct)
            yield _event(
                event="stage",
                name="push",
                phase="done",
                elapsed_ms=(time.perf_counter() - t3) * 1000.0,
                total_ms=total_ms(),
                details={
                    "backend": fhe_backend,
                    "ciphertext_bytes": int(bytes_pushed),
                },
            )
        else:
            yield _event(
                event="stage",
                name="store",
                phase="start",
                desc="Store ciphertext in local in-memory registry",
            )
            t3 = time.perf_counter()
            _server.templates[req.user_id] = ct
            yield _event(
                event="stage",
                name="store",
                phase="done",
                elapsed_ms=(time.perf_counter() - t3) * 1000.0,
                total_ms=total_ms(),
            )

        yield _event(
            event="result",
            task="enroll",
            user_id=req.user_id,
            total_ms=total_ms(),
        )

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.post("/authenticate/stream")
def authenticate_stream(req: AuthRequest) -> StreamingResponse:
    """Same pipeline as /authenticate but emits per-stage NDJSON events."""
    if _server is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    if _enclave_client is None and (_engine is None or _judge is None):
        raise HTTPException(status_code=503, detail="Server not initialized")
    if not _is_enrolled(req.user_id):
        raise HTTPException(
            status_code=404, detail=f"User '{req.user_id}' not enrolled"
        )
    # FR-8: hard-fail before streaming if user is locked out.
    locked, secs_remaining = _is_locked(req.user_id)
    if locked:
        raise HTTPException(
            status_code=423,
            detail=(
                f"user {req.user_id!r} locked: trust decayed below floor "
                f"or {TRUST_FAIL_STREAK_LOCK} consecutive fails; "
                f"retry in {secs_remaining:.0f} s"
            ),
        )
    # Validate nonce BEFORE the streaming response starts, so the
    # client gets a clean 401 instead of a stream that suddenly fails
    # mid-pipeline. Replay (reused / expired nonce) is explicit reject.
    consumed_nonce: str | None = None
    if req.nonce_hex is not None:
        if not _consume_challenge(req.nonce_hex):
            raise HTTPException(
                status_code=401,
                detail="challenge nonce missing, expired, or already consumed",
            )
        consumed_nonce = req.nonce_hex

    def gen() -> Iterator[str]:
        t0 = time.perf_counter()

        def total_ms() -> float:
            return (time.perf_counter() - t0) * 1000.0

        fhe_mode, fhe_backend = _fhe_topology()
        is_remote = fhe_mode == "remote"
        is_enclave = _enclave_client is not None
        backend_label = "enclave-worker" if is_enclave else (
            "remote" if is_remote else "local"
        )

        # FIDO2 two-step signature path (spec FR-6) only available when the
        # enclave worker is wired in AND the client supplied a nonce
        # that we already validated above (consumed_nonce).
        fido_active = bool(
            is_enclave and is_remote and consumed_nonce is not None
        )
        nonce_for_enclave = consumed_nonce if fido_active else None

        stages = [
            "inference",
            "encrypt",
            "remote_dist" if is_remote else "local_dist",
            "decrypt",
        ]
        if fido_active:
            stages.append("fido_verify")

        yield _event(
            event="start",
            task="authenticate",
            user_id=req.user_id,
            n_keystrokes=len(req.keystrokes),
            fhe_mode=fhe_mode,
            fhe_backend=fhe_backend,
            backend=backend_label,
            threshold=_current_threshold(),
            fido2=fido_active,
            stages=stages,
        )

        raw = np.array(req.keystrokes, dtype=np.float32)

        if is_enclave:
            # ---- inference + encrypt: one in-enclave IPC, two UI events ----
            yield _event(
                event="stage",
                name="inference",
                phase="start",
                desc="ONNX inference inside SGX enclave (Gramine)",
            )
            yield _event(
                event="stage",
                name="encrypt",
                phase="start",
                desc=f"CKKS encrypt inside enclave (poly_degree={_fhe_poly_degree}, scale={_fhe_scale_bits} bits)",
            )
            t_ipc = time.perf_counter()
            ct_live_bytes, worker_timings = _enclave_client.embed_and_encrypt(raw)
            t_after_ipc = time.perf_counter()
            inference_ms = float(worker_timings.get("inference_ms", 0.0))
            encrypt_ms = float(worker_timings.get("encrypt_ms", 0.0))
            ipc_overhead_ms = (t_after_ipc - t_ipc) * 1000.0 - inference_ms - encrypt_ms

            yield _event(
                event="stage",
                name="inference",
                phase="done",
                elapsed_ms=inference_ms,
                total_ms=total_ms(),
                details={
                    "embedding_dim": int(worker_timings.get("embedding_dim", 0)),
                    "embedding_l2": float(worker_timings.get("embedding_l2", 0.0)),
                    "location": "enclave",
                },
            )
            yield _event(
                event="stage",
                name="encrypt",
                phase="done",
                elapsed_ms=encrypt_ms,
                total_ms=total_ms(),
                details={
                    "poly_degree": _fhe_poly_degree,
                    "scale_bits": _fhe_scale_bits,
                    "ipc_overhead_ms": round(max(0.0, ipc_overhead_ms), 3),
                    "ct_bytes": int(worker_timings.get("ct_len", len(ct_live_bytes))),
                    "location": "enclave",
                },
            )
        else:
            # ---- legacy in-process inference + encrypt ----
            yield _event(
                event="stage",
                name="inference",
                phase="start",
                desc="ONNX inference: keystroke timing features -> embedding vector",
            )
            t1 = time.perf_counter()
            live_embedding = _engine.compute_embedding(raw)
            yield _event(
                event="stage",
                name="inference",
                phase="done",
                elapsed_ms=(time.perf_counter() - t1) * 1000.0,
                total_ms=total_ms(),
                details={
                    "embedding_dim": int(live_embedding.size),
                    "embedding_l2": float(np.linalg.norm(live_embedding)),
                    "location": "host-os",
                },
            )

            yield _event(
                event="stage",
                name="encrypt",
                phase="start",
                desc=f"CKKS encrypt (poly_degree={_fhe_poly_degree}, scale={_fhe_scale_bits} bits)",
            )
            t2 = time.perf_counter()
            ct_live = _server.ctx.encrypt(live_embedding.astype(np.float64))
            yield _event(
                event="stage",
                name="encrypt",
                phase="done",
                elapsed_ms=(time.perf_counter() - t2) * 1000.0,
                total_ms=total_ms(),
                details={
                    "poly_degree": _fhe_poly_degree,
                    "scale_bits": _fhe_scale_bits,
                    "location": "host-os",
                },
            )
            ct_live_bytes = None  # only used on enclave path

        # ---- Distance² on RP server ----
        dist_stage = "remote_dist" if is_remote else "local_dist"
        dist_desc = (
            f"RP server computes encrypted L2² (POST {fhe_backend}/distance)"
            if is_remote
            else "Compute encrypted L2² in-process"
        )
        yield _event(
            event="stage",
            name=dist_stage,
            phase="start",
            desc=dist_desc,
        )
        t3 = time.perf_counter()
        ct_threshold_bytes: bytes | None = None
        if is_enclave and _secure_compare_enabled:
            # Solution 2 (C1 fix): the blinded distance and the secure comparison
            # run together in the decrypt stage below, so there is nothing to
            # compute here. ct_dist_bytes is set to the blinded ciphertext there.
            ct_dist = None
            ct_dist_bytes = None
        elif is_enclave:
            ct_dist_bytes, ct_threshold_bytes = _server.compute_distance_bytes(
                req.user_id, ct_live_bytes,
            )
            ct_dist = None
        else:
            ct_dist = _server.compute_distance(req.user_id, ct_live)
            ct_dist_bytes = None
        dist_done_details: dict[str, Any] = {}
        if is_remote:
            dist_done_details["backend"] = fhe_backend
            remote_compute_ms = getattr(_server, "last_remote_compute_ms", None)
            if remote_compute_ms is not None:
                dist_done_details["remote_compute_ms"] = float(remote_compute_ms)
        # Surface on-wire ciphertext sizes both directions so the UI
        # can show actual bandwidth per cycle (uplink + downlink).
        if ct_live_bytes is not None:
            dist_done_details["ct_live_bytes"] = len(ct_live_bytes)
        if ct_dist_bytes is not None:
            dist_done_details["ct_dist_bytes"] = len(ct_dist_bytes)
        # Distance-oracle defense — when VM 2 adds per-cycle
        # r_n masking, surface that fact on the wire so the UI can
        # display the chip and the user understands Dist² is masked
        # before it crosses the host process.
        if ct_threshold_bytes is not None:
            dist_done_details["noise_injection"] = True
            dist_done_details["ct_threshold_bytes"] = len(ct_threshold_bytes)
        yield _event(
            event="stage",
            name=dist_stage,
            phase="done",
            elapsed_ms=(time.perf_counter() - t3) * 1000.0,
            total_ms=total_ms(),
            details=dist_done_details,
        )

        # ---- Decrypt + threshold compare (+ optional FIDO sign) ----
        masked_compare = is_enclave and ct_threshold_bytes is not None
        if masked_compare:
            decrypt_desc = (
                "Decrypt masked Dist² + masked τ inside SGX enclave, "
                "compare in masked domain (distance-oracle defense)"
            )
        elif is_enclave:
            decrypt_desc = "Decrypt inside SGX enclave, compare against threshold²"
        else:
            decrypt_desc = "Decrypt scalar with secret key, compare against threshold²"
        if fido_active:
            decrypt_desc += " + FIDO2 sign (verdict || nonce || sha256(ct_dist))"
        yield _event(
            event="stage",
            name="decrypt",
            phase="start",
            desc=decrypt_desc,
        )
        t4 = time.perf_counter()
        signature_bytes: bytes = b""
        fido_sign_ms: float | None = None
        if is_enclave:
            if _secure_compare_enabled:
                # Solution 2 (C1 fix): blinded distance + 2-party secure compare;
                # only the verdict bit leaks. The FIDO signature binds to the
                # blinded ciphertext, which becomes ct_dist_bytes for the RP's
                # /fido/verify re-hash below.
                passed, signature_bytes, ct_dist_bytes = _server.run_secure_compare(
                    req.user_id, ct_live_bytes, nonce_hex=nonce_for_enclave,
                )
                distance_squared = None
                threshold = None
                fido_sign_ms = None
            elif masked_compare:
                verdict, signature_bytes = (
                    _enclave_client.decrypt_and_judge_masked(
                        ct_dist_bytes, ct_threshold_bytes,
                        nonce_hex=nonce_for_enclave, user_id=req.user_id,
                    )
                )
                passed = bool(verdict["passed"])
                # The enclave masked judge now returns verdict only — no
                # masked Dist² or τ crosses back to the host, so there is
                # no number to report on this path.
                distance_squared = None
                threshold = None
                fido_sign_ms = verdict.get("fido_sign_ms")
            else:
                verdict, signature_bytes = _enclave_client.decrypt_and_judge(
                    ct_dist_bytes, nonce_hex=nonce_for_enclave, user_id=req.user_id,
                )
                passed = bool(verdict["passed"])
                distance_squared = float(verdict["distance_squared"])
                threshold = float(verdict["threshold"])
                fido_sign_ms = verdict.get("fido_sign_ms")
        else:
            result = _judge.judge(ct_dist)
            passed = bool(result.passed)
            distance_squared = float(result.distance_squared)
            threshold = float(_judge.threshold)
        decrypt_details: dict[str, Any] = {
            "distance_squared": distance_squared,
            "threshold": threshold,
            "passed": passed,
            "location": "enclave" if is_enclave else "host-os",
        }
        if masked_compare:
            decrypt_details["noise_injection"] = True
            # Verdict-only masked judge: no numeric distance/threshold
            # crosses back to the host. Null these so the UI cannot
            # render a placeholder as a real distance.
            decrypt_details["distance_squared"] = None
            decrypt_details["threshold"] = None
        if fido_active and signature_bytes:
            decrypt_details["signature_bytes"] = len(signature_bytes)
            decrypt_details["signature_hex_head"] = signature_bytes[:8].hex()
            if fido_sign_ms is not None:
                decrypt_details["fido_sign_ms"] = float(fido_sign_ms)
        yield _event(
            event="stage",
            name="decrypt",
            phase="done",
            elapsed_ms=(time.perf_counter() - t4) * 1000.0,
            total_ms=total_ms(),
            details=decrypt_details,
        )

        # ---- FIDO2 verify on RP server ----
        fido_accepted: bool | None = None
        if fido_active:
            yield _event(
                event="stage",
                name="fido_verify",
                phase="start",
                desc=f"POST {fhe_backend}/fido/verify (RP checks signature under registered PubK_FIDO)",
            )
            t5 = time.perf_counter()
            try:
                verify_result = _server.fido_verify(
                    user_id=req.user_id,
                    nonce_hex=req.nonce_hex,
                    passed=passed,
                    signature_bytes=signature_bytes,
                    ct_dist_bytes=ct_dist_bytes,
                )
                fido_accepted = bool(verify_result.get("accepted", False))
            except Exception as e:  # noqa: BLE001
                fido_accepted = False
                verify_result = {"accepted": False, "error": str(e)}
            yield _event(
                event="stage",
                name="fido_verify",
                phase="done",
                elapsed_ms=(time.perf_counter() - t5) * 1000.0,
                total_ms=total_ms(),
                details={
                    "accepted": fido_accepted,
                    "backend": fhe_backend,
                    **{k: v for k, v in verify_result.items() if k != "accepted"},
                },
            )
            # server only trusts b after FIDO2 sig verifies.
            # If sig fails, downgrade verdict regardless of FHE result.
            if not fido_accepted:
                passed = False

        # FR-8: drive the per-user trust EMA. This is the canonical
        # point of truth for "did the user authenticate" -- it sits
        # after the FIDO downgrade, so a FIDO failure counts as a fail
        # even when FHE Dist² was below threshold.
        trust_state = _update_trust(req.user_id, bool(passed))

        # FR-9: integrate the live sample into the user's template
        # only on a verdict-pass cycle. We don't want to drift the
        # template toward a failed authenticate (could be impostor or
        # tired user; either way not signal to absorb).
        template_update_ms: float | None = None
        if (
            passed
            and is_enclave
            and ct_live_bytes is not None
            and isinstance(_server, EnclaveBackedRemoteFHEServer)
        ):
            try:
                tu = _server.update_template_bytes(req.user_id, ct_live_bytes)
                template_update_ms = float(tu.get("compute_ms", 0.0))
            except Exception as e:  # noqa: BLE001
                # Template update failure must NOT fail the authenticate
                # itself -- the user's session is already validated.
                template_update_ms = -1.0
                yield _event(
                    event="warning",
                    name="template_update",
                    detail=str(e),
                )

        result_payload = dict(
            event="result",
            task="authenticate",
            user_id=req.user_id,
            passed=passed,
            distance_squared=distance_squared,
            threshold=threshold,
            total_ms=total_ms(),
            trust_score=round(trust_state.trust_score, 4),
            fail_streak=trust_state.fail_streak,
            locked=trust_state.locked_until > time.time(),
        )
        if masked_compare:
            # Verdict-only masked judge: mark the result protected and
            # null the numeric fields so the browser doesn't render the
            # 0.0 placeholder as a real distance.
            result_payload["noise_injection"] = True
            result_payload["distance_squared"] = None
            result_payload["threshold"] = None
        if fido_active:
            result_payload["fido_accepted"] = fido_accepted
        yield _event(**result_payload)

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.get("/attestation")
def attestation() -> dict[str, Any]:
    """Publish the enclave's identity for client-side pinning.

    Two flavors live side-by-side:

    1. DCAP-lite (this endpoint): server self-reports MRENCLAVE +
       mr_signer + FIDO pubkey extracted at startup from
       gramine.sig. Cheap to fetch; not cryptographically chained
       to Intel. A malicious host could lie.

    2. Real DCAP (GET /attestation/quote): server returns an
       Intel-signed ECDSA quote produced by the SGX QE3 inside the
       enclave. Browser forwards to Azure Attestation Service for
       verification; the resulting JWT proves the same MRENCLAVE is
       loaded in actual SGX hardware. Costs ~50-200 ms to generate.

    The browser-side script should pin MRENCLAVE against a hardcoded
    constant. DCAP-lite gives the value cheaply for display; the
    /attestation/quote response is what to verify against if the
    chain needs to be hardware-rooted.
    """
    return {
        "mrenclave_hex": _mrenclave_hex,
        "mr_signer_hex": _mrsigner_hex,
        "fido_pubkey_der_b64": _fido_pubkey_b64,
        "attestation_kind": "dcap-lite",
        "verifiable": False,
        "limitations": (
            "MRENCLAVE is reported by the host-OS uvicorn process "
            "(extracted from gramine.sig at startup). A malicious host "
            "could lie. Use /attestation/quote for the Intel-signed "
            "version verifiable via Azure Attestation Service."
        ),
        "real_dcap_available": _enclave_client is not None,
        # Pinned MRENCLAVE that the browser-side script compares
        # against. Operators rotate this when they intentionally
        # re-sign the enclave.
        "expected_mrenclave_hex": _mrenclave_hex,
    }


@app.get("/attestation/quote")
def attestation_quote() -> dict[str, Any]:
    """Return a fresh DCAP attestation quote from the enclave.

    Requires the enclave to be running under a Gramine manifest with
    sgx.remote_attestation = "dcap" AND the host AESM to have the
    quote-ex plugin loaded. Browser flow:

      1. GET /attestation/quote on page load.
      2. POST quote + runtime_data to Azure Attestation Service
         endpoint listed in the ``verifier`` field.
      3. AAS returns a Microsoft-signed JWT containing mr_enclave,
         mr_signer, report_data, sgx_collateral, TCB status.
      4. Verify JWT signature against AAS JWKS, compare mr_enclave
         to the value from /attestation (or hardcoded pin). Green
         badge = enclave identity confirmed by Intel signing chain.

    The 64-byte report_data is sha256(fido_pubkey_der) || zero_pad[32]
    so the verifier can also bind this quote to the FIDO public key
    that signs /authenticate verdicts.
    """
    if _enclave_client is None:
        raise HTTPException(
            status_code=503,
            detail="DCAP quote requires enclave worker (cfg.enclave.use_worker=true)",
        )
    import base64 as _b64

    t0 = time.perf_counter()
    try:
        report_data, quote, quote_ms = _enclave_client.get_quote()
    except Exception as e:  # noqa: BLE001
        # Fall through to a 503 with the underlying error so the
        # client knows whether it's a missing plugin, an AESM error,
        # or a Gramine config issue.
        raise HTTPException(
            status_code=503,
            detail=f"enclave quote generation failed: {type(e).__name__}: {e}",
        )

    # AAS verifies the binding by hashing the `runtime_data` it
    # receives and comparing the result to the first 32 bytes of
    # report_data inside the quote. The worker sets
    # report_data = sha256(fido_pubkey_der) || zero_pad[32], so the
    # caller must POST runtime_data = fido_pubkey_der (the raw bytes
    # that were hashed), NOT report_data itself.
    runtime_data = _b64.b64decode(_fido_pubkey_b64) if _fido_pubkey_b64 else b""
    return {
        "quote_b64": _b64.b64encode(quote).decode(),
        "runtime_data_b64": _b64.b64encode(runtime_data).decode(),
        "runtime_data_bytes": len(runtime_data),
        "report_data_b64": _b64.b64encode(report_data).decode(),
        "report_data_bytes": len(report_data),
        "quote_bytes": len(quote),
        "enclave_quote_ms": quote_ms,
        "rpc_wall_ms": (time.perf_counter() - t0) * 1000.0,
        "verifier": "https://sharedeus.eus.attest.azure.net/attest/SgxEnclave?api-version=2022-08-01",
        "expected_mrenclave_hex": _mrenclave_hex,
    }


@app.get("/challenge")
def challenge(
    user_id: str | None = None,
    prev_nonce_hex: str | None = None,
    prev_verdict: bool | None = None,
) -> dict[str, Any]:
    """Issue the next FIDO2 challenge nonce (hex-encoded).

    Two modes:

      Legacy (no user_id query param): plain `secrets.token_hex(32)`,
        record in the TTL replay store, return it. Behaves identical
        to the pre-FR-7 single-shot flow.

      Chained (user_id is set, FR-7): derive
        ``nonce_{n+1} = HMAC_SHA256(server_seed, nonce_n || verdict_n
                                                || user_id)[:32]``.
        Caller supplies prev_nonce_hex + prev_verdict from their own
        last cycle. The server tracks the latest valid head of the
        chain per user; if prev_nonce_hex doesn't match the recorded
        head, the chain is considered stale and we mint a fresh root
        nonce (the response includes ``chain_reset=True`` so the
        client can warn / re-enroll its tracker).

    /authenticate verifies the nonce is fresh (within TTL), unconsumed,
    and matches the signature the enclave produces. The chain
    derivation itself doesn't need to be re-verified by /authenticate
    -- the HMAC seed never leaves the host and prev_nonce_hex is
    public anyway, so the chain's value is bookkeeping integrity, not
    additional crypto secrecy.
    """
    if user_id is None:
        nonce_hex = _issue_challenge()
        return {
            "nonce_hex": nonce_hex,
            "ttl_s": _CHALLENGE_TTL_S,
            "issued_at": time.time(),
        }
    prev_v = bool(prev_verdict) if prev_verdict is not None else False
    prior_head = _CHAIN_HEAD.get(user_id)
    nonce_hex = _issue_chained_challenge(user_id, prev_nonce_hex, prev_v)
    chain_reset = bool(prev_nonce_hex and prev_nonce_hex != prior_head)
    return {
        "nonce_hex": nonce_hex,
        "ttl_s": _CHALLENGE_TTL_S,
        "issued_at": time.time(),
        "chain_mode": True,
        "chain_reset": chain_reset,
        "prev_nonce_hex": prev_nonce_hex,
    }


@app.get("/trust/{user_id}")
def trust_status(user_id: str) -> dict[str, Any]:
    """Inspect FR-8 trust state for a user. Useful for debugging + UI."""
    s = _get_trust(user_id)
    now = time.time()
    locked = s.locked_until > now
    fresh, age = _session_fresh(user_id, now)
    return {
        "user_id": user_id,
        "trust_score": round(s.trust_score, 4),
        "fail_streak": s.fail_streak,
        "locked": locked,
        "locked_until_epoch": s.locked_until if locked else None,
        "seconds_until_unlock": max(0.0, s.locked_until - now) if locked else 0.0,
        # M5: a session with no verdict within the freshness deadline is stale
        # (verdicts may be suppressed by an untrusted host or the network). A
        # relying party should gate on `authorized`, which fails closed on a
        # lockout OR on staleness, so a hijacked session whose verdicts are
        # withheld is still revoked.
        "fresh": fresh,
        "seconds_since_verdict": None if age == float("inf") else round(age, 3),
        "authorized": (not locked) and fresh,
        "policy": {
            "alpha_pass": TRUST_ALPHA_PASS,
            "alpha_fail": TRUST_ALPHA_FAIL,
            "fail_streak_lock": TRUST_FAIL_STREAK_LOCK,
            "trust_floor": TRUST_FLOOR,
            "lock_duration_s": TRUST_LOCK_DURATION_S,
            "freshness_deadline_s": TRUST_FRESHNESS_DEADLINE_S,
        },
    }


@app.post("/trust/{user_id}/reset")
def trust_reset(user_id: str) -> dict[str, Any]:
    """Operator override: wipe a user's lockout and reset trust to initial.

    Intended for demo / debugging. In production this would gate on
    operator authentication (out of scope for the thesis prototype).
    """
    _trust.pop(user_id, None)
    return {"status": "reset", "user_id": user_id}


@app.get("/health")
def health() -> dict[str, Any]:
    if _server is None:
        body_early: dict[str, Any] = {
            "status": "not_ready",
            "mobile_enabled": _mobile_engine is not None,
        }
        if _mobile_engine is not None:
            body_early["mobile"] = {
                "threshold": _mobile_engine.threshold,
                "ks_weight": _mobile_engine.keystroke_weight,
                "accel_weight": _mobile_engine.accel_weight,
                "n_enrolled": len(_mobile_engine.enrolled_users()),
            }
        return body_early
    if _enclave_client is not None:
        initialized = True
        backend_kind = "enclave-worker"
    elif _engine is not None:
        initialized = True
        backend_kind = "in-process"
    else:
        initialized = False
        backend_kind = "uninitialized"

    fhe_mode, fhe_backend = _fhe_topology()
    mobile_protected = _mobile_enclave_ready()
    body: dict[str, Any] = {
        "status": "ok" if initialized else "not_ready",
        "config_path": str(_resolve_config_path()),
        "threshold_source": _threshold_source,
        "threshold": _current_threshold(),
        "fhe_mode": fhe_mode,
        "fhe_backend": fhe_backend,
        "trusted_backend": backend_kind,
        "mobile_enabled": mobile_protected or _mobile_engine is not None,
    }
    if mobile_protected:
        body["mobile"] = {
            "threshold": _mobile_threshold,
            "protected": True,
            "n_enrolled": sum(
                1 for u in _server.templates if u.startswith(MOBILE_REMOTE_PREFIX)
            ),
        }
    elif _mobile_engine is not None:
        body["mobile"] = {
            "threshold": _mobile_engine.threshold,
            "ks_weight": _mobile_engine.keystroke_weight,
            "accel_weight": _mobile_engine.accel_weight,
            "n_enrolled": len(_mobile_engine.enrolled_users()),
            "protected": False,
        }
    if _enclave_client is not None:
        try:
            worker = _enclave_client.health()
            body["enclave"] = {
                "embedding_dim": worker.get("embedding_dim"),
                "sequence_length": worker.get("sequence_length"),
                "key_fingerprint": worker.get("key_fingerprint"),
                "keys_loaded_from_disk": worker.get("keys_loaded_from_disk"),
            }
        except Exception as e:  # noqa: BLE001
            body["enclave_error"] = str(e)
    return body


@app.get("/users")
def list_users() -> dict[str, list[str]]:
    """List the user IDs that currently have an encrypted template."""
    if _server is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    return {"users": sorted(_server.templates.keys())}


@app.delete("/users/{user_id}", status_code=204)
def delete_user(user_id: str) -> None:
    """Remove a single user's encrypted template.

    On the enclave-backed path a mobile user holds BOTH a 4-modal (``mobile::``)
    and a touch-zeroed 3-modal (``mobile3::``) template plus per-user tau
    overrides on VM 2. When the deleted id is a mobile remote id, purge BOTH
    templates and their tau overrides via ``delete_mobile`` so no ``mobile3::``
    template or threshold override is orphaned on VM 2 (a legacy mobile user
    with only the 4-modal template still deletes cleanly: the absent
    ``mobile3::`` sibling 404s harmlessly, and delete_mobile pops both in-memory
    ids). A plain keystroke id, or any non-enclave backend, keeps the unchanged
    single in-memory delete, so a non-mobile / not-enrolled id never surfaces a
    new error.
    """
    if _server is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    if user_id not in _server.templates:
        raise HTTPException(status_code=404, detail=f"User '{user_id}' not enrolled")
    mobile_base = (
        _mobile_base_id(user_id)
        if isinstance(_server, EnclaveBackedRemoteFHEServer)
        else None
    )
    if mobile_base is not None:
        _server.delete_mobile(mobile_base)
    else:
        del _server.templates[user_id]
    return None


@app.post("/reset", status_code=204)
def reset_all() -> None:
    """Clear every enrolled template -- demo convenience only."""
    if _server is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    _server.templates.clear()
    return None


@app.get("/", include_in_schema=False, response_model=None)
def root():
    """Serve the browser demo with a per-deploy cache-bust on JS/CSS.

    Browsers aggressively cache /web/app.js and /web/style.css and the
    default StaticFiles mount sends no Cache-Control. To avoid users
    seeing stale dropdown logic / styling after a redeploy, the index
    file contains literal ``__VER__`` placeholders in the script + link
    tags; on each request we replace them with the max mtime across
    app.js, style.css, and index.html itself. Editing any of those
    bumps the version automatically.
    """
    index = _WEB_DIR / "index.html"
    if not index.is_file():
        return {"message": "FHE-FIDO-Bio API. Use /health, /enroll, /authenticate."}
    sources = [index, _WEB_DIR / "app.js", _WEB_DIR / "style.css"]
    mtime = max(int(p.stat().st_mtime) for p in sources if p.is_file())
    html = index.read_text(encoding="utf-8").replace("__VER__", str(mtime))
    return HTMLResponse(content=html)
