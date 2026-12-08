"""In-enclave crypto worker (Gramine-SGX entrypoint).

Spec mapping (requirement FR-5):

  This worker hosts the four operations the spec requires to live
  inside the SGX enclave:

    1. ONNX inference     (raw keystrokes -> 128-d embedding)
    2. CKKS encrypt       (embedding -> ciphertext)
    3. CKKS decrypt       (distance² ciphertext -> scalar)
    4. Threshold compare  (scalar < tau? -> verdict bit b)

  uvicorn / FastAPI / cloudflared run in Normal World on the same VM
  (Trusted Authenticator host OS) and talk to this worker over a Unix
  domain socket. Only ciphertext crosses the wire to the RP server
  (VM 2).

Invocation:

  Production:
    gramine-sgx python3 -m src.enclave.worker

  Development / CI without SGX hardware:
    gramine-direct python3 -m src.enclave.worker
    python3 -m src.enclave.worker

Environment:
  FHE_FIDO_CONFIG       path to deploy.yaml (same as src.server.app)
  FHE_FIDO_REPO         repo root if launched inside a Gramine mount
  FHE_FIDO_WORKER_ADDR  worker listen address, default 127.0.0.1:17000.
                        TCP loopback rather than AF_UNIX because
                        Gramine's AF_UNIX inodes stay inside the LibOS
                        namespace -- host-OS uvicorn cannot connect to
                        them. The TCP socket path goes through the host
                        kernel's network stack, which Gramine relays
                        via OCALL.

The worker handles one client connection at a time. uvicorn opens a
fresh connection per startup and then reuses it for every request.
Closing the connection drops back to accept() — uvicorn restart is
transparent.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(os.environ.get("FHE_FIDO_REPO", Path.cwd())).resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.enclave.enclave_engine import EnclaveEngine  # noqa: E402
from src.enclave.protocol import (  # noqa: E402
    ProtocolError,
    recv_request,
    send_error,
    send_response,
)
from src.enclave.threshold_judge import ThresholdJudge  # noqa: E402
from src.fhe.key_store import load_or_create  # noqa: E402
from src.fhe.serialization import (  # noqa: E402
    deserialize_ciphertext,
    serialize_eval_mult_key,
    serialize_eval_rotation_keys,
    serialize_to_bytes,
)
from src.fido.credential import (  # noqa: E402
    FidoCredential,
    load_or_create as load_or_create_fido,
)
from src.fhe import secure_compare as sc  # noqa: E402
from src.fhe.secure_compare_relay import (  # noqa: E402
    RelaySession,
    decode_batch,
    encode_batch,
    serialize_public_schemes,
)


def _resolve_listen_addr() -> tuple[str, int]:
    """Parse FHE_FIDO_WORKER_ADDR as ``host:port`` (defaults to 127.0.0.1:17000).

    Always loopback by default -- the worker listens on the local
    network namespace so only this VM's processes can reach it. uvicorn
    on the host OS connects via this address.
    """
    addr = os.environ.get("FHE_FIDO_WORKER_ADDR", "127.0.0.1:17000")
    if ":" not in addr:
        raise RuntimeError(f"FHE_FIDO_WORKER_ADDR must be host:port, got {addr!r}")
    host, port_s = addr.rsplit(":", 1)
    return host, int(port_s)


def _resolve_config_path() -> Path:
    return Path(os.environ.get("FHE_FIDO_CONFIG", "configs/default.yaml"))


def _maybe_load_fused_engine(cfg: dict[str, Any]) -> Any:
    """Optionally build the N-modal fused encoder for the mobile path.

    Returns a ``FusedEnclaveEngine`` when ``cfg["enclave"]["mobile"]`` is
    present and every modality artifact exists; otherwise ``None``
    (keystroke-only deploy). Two config shapes are accepted:

      * ``modalities``: an ordered list of ``{name, run|onnx|scaler, weight}``
        entries (the N-modal form). ``run`` resolves to
        ``models/<run>/encoder.onnx`` + ``models/<run>/scaler.pkl`` unless an
        explicit ``onnx``/``scaler`` overrides it.
      * legacy ``keystroke_onnx`` / ``accel_onnx`` / ``*_scaler`` keys (2-modal).

    A mobile block that points at absent files or carries a malformed spec
    (e.g. a bare, non-bundle scaler the ONNX loader can't read) disables the
    path with a log line instead of crashing, so a host that never trained the
    tablet models still boots the keystroke path.
    """
    mobile_cfg = (cfg.get("enclave") or {}).get("mobile")
    if not mobile_cfg:
        return None
    from src.enclave.fused_engine import FusedEnclaveEngine, OnnxModalitySpec

    def _abs(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else REPO_ROOT / path

    try:
        modalities_cfg = mobile_cfg.get("modalities")
        if modalities_cfg:
            specs = [
                OnnxModalitySpec(
                    name=m["name"],
                    onnx=_abs(m.get("onnx", f"models/{m['run']}/encoder.onnx")),
                    scaler=_abs(m.get("scaler", f"models/{m['run']}/scaler.pkl")),
                    weight=float(m["weight"]),
                )
                for m in modalities_cfg
            ]
            return FusedEnclaveEngine(specs)
        return FusedEnclaveEngine(
            keystroke_onnx=_abs(mobile_cfg["keystroke_onnx"]),
            accel_onnx=_abs(mobile_cfg["accel_onnx"]),
            keystroke_scaler=_abs(mobile_cfg["keystroke_scaler"]),
            accel_scaler=_abs(mobile_cfg["accel_scaler"]),
        )
    except (FileNotFoundError, KeyError, ValueError, TypeError) as e:
        print(f"[worker] mobile fused engine disabled: {e}", flush=True)
        return None


def _load_components() -> tuple[
    EnclaveEngine, Any, ThresholdJudge, FidoCredential, Any, dict[str, Any],
]:
    """Boot the in-enclave crypto components from the deploy config.

    Returns (engine, ctx, judge, fido_cred, fused_engine, cfg_summary). The
    CryptoContext is held here (not returned through key_store) so
    that subsequent ops can encrypt/decrypt without round-tripping
    the heavyweight context. fido_cred is the ECDSA P-256 keypair
    used for FIDO2 two-step signature (spec FR-6).
    """
    cfg_path = _resolve_config_path()
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    model_path = Path(cfg["enclave"]["model_path"])
    if not model_path.is_absolute():
        model_path = REPO_ROOT / model_path
    scaler_bundle_path = cfg["enclave"].get("scaler_bundle_path")
    if scaler_bundle_path is not None:
        scaler_bundle_path = Path(scaler_bundle_path)
        if not scaler_bundle_path.is_absolute():
            scaler_bundle_path = REPO_ROOT / scaler_bundle_path

    engine = EnclaveEngine(
        model_path=model_path,
        embedding_dim=cfg["model"]["embedding_dim"],
        scaler_bundle_path=scaler_bundle_path,
        sequence_length=cfg["data"].get("sequence_length"),
    )

    keys_dir_cfg = cfg["fhe"].get("keys_dir")
    keys_dir: Path | None = None
    if keys_dir_cfg is not None:
        keys_dir = Path(keys_dir_cfg)
        if not keys_dir.is_absolute():
            keys_dir = REPO_ROOT / keys_dir

    # M3 Phase-C: remember the sealed mount so the per-user Trivium key store
    # (provision_trivium_key + the recover handler) can read/write it.
    global _KEYS_DIR
    _KEYS_DIR = keys_dir

    # the secret key alone is written to the Gramine
    # MRSIGNER-encrypted mount (cfg fhe.sealed_dir, typically /sealed).
    # Unset = secret key stays in keys_dir (dev / non-SGX; not sealed).
    sealed_dir_cfg = cfg["fhe"].get("sealed_dir")
    sealed_dir: Path | None = None
    if sealed_dir_cfg is not None:
        sealed_dir = Path(sealed_dir_cfg)
        if not sealed_dir.is_absolute():
            sealed_dir = REPO_ROOT / sealed_dir

    poly_degree = int(cfg["fhe"]["poly_degree"])
    scale_bits = int(cfg["fhe"]["scale_bits"])
    security_level = int(cfg["fhe"]["security_level"])

    # Rotation-key sizing for the fused mobile path. VM 2's encrypted distance
    # rotation-sum on an N*embedding_dim-d fused vector needs an EvalRotate key
    # at shift N*embedding_dim//2; create_ckks_context generates power-of-two
    # shifts up to max(128, embedding_dim//2). The single-modal keystroke path
    # is embedding_dim (128) and unaffected. Sizing off the CONFIGURED modality
    # count (not the built engine) so the key set is correct even if the fused
    # engine later fails to load. NOTE (out of scope, Step 6): a persisted
    # keys_dir already holding a 128-shift bundle is reused as-is by load_keys
    # (it does not re-check the key count), so the enlarged bundle only takes
    # effect on a fresh keygen and must be re-provisioned to VM 2 on SGX.
    model_embedding_dim = int(cfg["model"]["embedding_dim"])
    rotation_dim = model_embedding_dim
    _mobile_cfg = (cfg.get("enclave") or {}).get("mobile") or {}
    _mobile_mods = _mobile_cfg.get("modalities")
    if _mobile_mods:
        rotation_dim = max(rotation_dim, model_embedding_dim * len(_mobile_mods))

    ctx, loaded_from_disk, fingerprint = load_or_create(
        keys_dir,
        poly_degree=poly_degree,
        scale_bits=scale_bits,
        security_level=security_level,
        embedding_dim=rotation_dim,
        sealed_dir=sealed_dir,
    )

    threshold_override = cfg["enclave"].get("threshold_override_squared")
    metrics_path = cfg["enclave"].get("metrics_path")
    if threshold_override is not None:
        judge = ThresholdJudge(ctx=ctx, threshold=float(threshold_override))
        threshold_source = "config:threshold_override_squared"
    elif metrics_path:
        metrics_path = Path(metrics_path)
        if not metrics_path.is_absolute():
            metrics_path = REPO_ROOT / metrics_path
        if metrics_path.exists():
            judge = ThresholdJudge.from_metrics_file(ctx=ctx, metrics_path=metrics_path)
            threshold_source = f"metrics:{metrics_path}"
        else:
            judge = ThresholdJudge(ctx=ctx, threshold=cfg["enclave"]["threshold_init"])
            threshold_source = "config:threshold_init (metrics_path missing)"
    else:
        judge = ThresholdJudge(ctx=ctx, threshold=cfg["enclave"]["threshold_init"])
        threshold_source = "config:threshold_init"

    # FIDO2 P-256 credential (spec FR-6). Lives alongside the
    # CKKS bundle on disk; pubkey is published to the RP server during
    # enrollment, privkey never leaves the enclave.
    if keys_dir is None:
        raise RuntimeError(
            "FIDO credential requires keys_dir to be set in cfg.fhe.keys_dir"
        )
    fido_cred, fido_loaded = load_or_create_fido(keys_dir)

    fused_engine = _maybe_load_fused_engine(cfg)

    summary = {
        "poly_degree": poly_degree,
        "scale_bits": scale_bits,
        "security_level": security_level,
        "keys_loaded_from_disk": loaded_from_disk,
        "key_fingerprint": fingerprint,
        "fido_loaded_from_disk": fido_loaded,
        "threshold": float(judge.threshold),
        "threshold_source": threshold_source,
        "embedding_dim": int(cfg["model"]["embedding_dim"]),
        "sequence_length": cfg["data"].get("sequence_length"),
        "mobile_enabled": fused_engine is not None,
        # Ordered modality list the enclave fuses (empty when mobile disabled),
        # so the host can size the VM 2 distance fold + forward the right
        # feature arrays without duplicating the deploy config.
        "mobile_modalities": (
            list(fused_engine.modalities) if fused_engine is not None else []
        ),
        "mobile_fused_dim": (
            model_embedding_dim * len(fused_engine.modalities)
            if fused_engine is not None else 0
        ),
    }
    return engine, ctx, judge, fido_cred, fused_engine, summary


# M3 Phase-C: the MRSIGNER-sealed keys_dir (``/sealed`` in production), captured
# once at boot so the per-user sealed Trivium key store can read/write it. None
# on a dev box without a configured keys_dir (the legacy header path still works).
_KEYS_DIR: "Path | None" = None


# M3: Trivium keystream must never be reused. The keystream is a function of
# (key, IV); reusing a pair lets an observer XOR two transcipher ciphertexts
# and recover the XOR of the two embeddings. The enclave rejects any (key, IV)
# pair it has already accepted. This process-local guard covers the legacy
# per-request-key path; the Phase-C sealed path uses a durable monotonic IV
# high-water mark instead (src/transcipher/sealed_key_store.py).
_seen_trivium_iv: set[tuple[bytes, bytes]] = set()


def _check_trivium_iv_unique(key: bytes, iv: bytes) -> None:
    """Reject a (key, IV) pair already accepted, to deny keystream reuse."""
    pair = (key, iv)
    if pair in _seen_trivium_iv:
        raise ProtocolError(
            "trivium (key, IV) reuse rejected: keystream reuse would leak the "
            "embedding difference"
        )
    _seen_trivium_iv.add(pair)


def _handle_provision_trivium_key(
    header: dict[str, Any],
) -> tuple[dict[str, Any], bytes]:
    """M3 Phase-C: generate a per-user Trivium key INSIDE the enclave, seal it
    to the MRSIGNER mount, and return it ECIES-wrapped to the enrolling client.

    The client sends its ephemeral P-256 public key (DER, base64) up; the enclave
    wraps the freshly generated key to it (ECDH -> HKDF -> AES-GCM) so the
    untrusted host only ever relays ciphertext. The enclave keeps the key sealed
    and returns its own ephemeral public key + nonce + wrapped key. The enclave's
    identity is vouched for by the DCAP attestation channel, so a host MITM
    cannot substitute a key it controls.
    """
    import base64

    from src.transcipher.key_exchange import wrap_key_for_client
    from src.transcipher.sealed_key_store import generate_and_seal_key

    if _KEYS_DIR is None:
        raise ProtocolError(
            "provision_trivium_key: no sealed keys_dir configured (set "
            "cfg.fhe.keys_dir to the MRSIGNER mount)"
        )
    user_id = header.get("user_id")
    client_pub_b64 = header.get("client_pubkey_der_b64")
    if not isinstance(user_id, str) or not user_id:
        raise ProtocolError("provision_trivium_key: missing user_id")
    if not isinstance(client_pub_b64, str):
        raise ProtocolError("provision_trivium_key: missing client_pubkey_der_b64")
    try:
        client_pub_der = base64.b64decode(client_pub_b64)
    except (ValueError, base64.binascii.Error) as e:
        raise ProtocolError(f"provision_trivium_key: client pubkey b64 parse: {e}") from e

    key = generate_and_seal_key(_KEYS_DIR, user_id)
    wrapped = wrap_key_for_client(client_pub_der, key)
    return (
        {
            "status": "ok",
            "user_id": user_id,
            "enclave_eph_pubkey_der_b64": base64.b64encode(
                wrapped["enclave_eph_pubkey_der"]
            ).decode(),
            "nonce_b64": base64.b64encode(wrapped["nonce"]).decode(),
            "wrapped_key_b64": base64.b64encode(wrapped["wrapped"]).decode(),
        },
        b"",
    )


def _handle_trivium_recover_and_encrypt(
    header: dict[str, Any], blob: bytes, ctx: Any,
) -> tuple[dict[str, Any], bytes]:
    """FR-3 Trivium-BTF: receive a 192-byte Trivium ciphertext from the host,
    decrypt classically inside the enclave, dequantise to a 128-float embedding,
    encrypt to CKKS, return ct bytes.

    Phase C (sealed path): when the header carries a ``user_id`` that has a
    sealed per-user Trivium key, the host sends ONLY the ciphertext + a monotonic
    IV -- the key never crosses the host. The enclave loads the sealed key and
    enforces a durable monotonic IV high-water mark (replay/reuse rejection that
    survives a worker restart).

    Legacy path (benchmark / unprovisioned user): the key still travels in the
    header as ``trivium_key_hex``; the process-local (key, IV) reuse guard
    applies. This keeps the standalone transcipher benchmark working.
    """
    import base64  # noqa: F401  (kept symmetric with the provision handler)

    from src.transcipher.quantise import EMBEDDING_DIM, dequantise_uint12
    from src.transcipher.sealed_key_store import (
        check_and_advance_iv, load_sealed_key,
    )
    from src.transcipher.trivium import (
        TRIVIUM_IV_BYTES, TRIVIUM_KEY_BYTES, trivium_encrypt,
    )

    iv_hex = header.get("trivium_iv_hex")
    if not isinstance(iv_hex, str):
        raise ProtocolError(
            "trivium_recover_and_encrypt header missing trivium_iv_hex"
        )
    try:
        iv = bytes.fromhex(iv_hex)
    except ValueError as e:
        raise ProtocolError(f"trivium iv hex parse failed: {e}") from e
    if len(iv) != TRIVIUM_IV_BYTES:
        raise ProtocolError(
            f"trivium iv wrong size: {len(iv)} (expected {TRIVIUM_IV_BYTES})"
        )

    user_id = header.get("user_id")
    sealed_key: bytes | None = None
    if isinstance(user_id, str) and user_id and _KEYS_DIR is not None:
        sealed_key = load_sealed_key(_KEYS_DIR, user_id)

    if sealed_key is not None:
        # Phase C: key never crossed the host; durable monotonic IV guard.
        key = sealed_key
        check_and_advance_iv(_KEYS_DIR, user_id, iv)
        key_source = "sealed"
    else:
        # Legacy: per-request key in the header.
        key_hex = header.get("trivium_key_hex")
        if not isinstance(key_hex, str):
            raise ProtocolError(
                "trivium_recover_and_encrypt: no sealed key for this user and "
                "no trivium_key_hex in header"
            )
        try:
            key = bytes.fromhex(key_hex)
        except ValueError as e:
            raise ProtocolError(f"trivium key hex parse failed: {e}") from e
        if len(key) != TRIVIUM_KEY_BYTES:
            raise ProtocolError(
                f"trivium key wrong size: {len(key)} (expected {TRIVIUM_KEY_BYTES})"
            )
        _check_trivium_iv_unique(key, iv)
        key_source = "header"

    t0 = time.perf_counter()
    quantised = trivium_encrypt(key, iv, blob)  # symmetric: decrypt
    t1 = time.perf_counter()
    embedding, _stats = dequantise_uint12(quantised)
    t2 = time.perf_counter()
    if embedding.shape != (EMBEDDING_DIM,):
        raise ProtocolError(
            f"dequantised embedding has shape {embedding.shape}, "
            f"expected ({EMBEDDING_DIM},)"
        )
    ct = ctx.encrypt(embedding.astype(np.float64))
    t3 = time.perf_counter()
    ct_bytes = serialize_to_bytes(ct)
    t4 = time.perf_counter()

    return (
        {
            "status": "ok",
            "trivium_decrypt_ms": (t1 - t0) * 1000.0,
            "dequantise_ms": (t2 - t1) * 1000.0,
            "encrypt_ms": (t3 - t2) * 1000.0,
            "serialize_ms": (t4 - t3) * 1000.0,
            "embedding_dim": int(embedding.size),
            "embedding_l2": float(np.linalg.norm(embedding)),
            "ct_len": len(ct_bytes),
            "payload_in_bytes": len(blob),
            "key_source": key_source,
        },
        ct_bytes,
    )


def _handle_get_public_bundle(_header: dict[str, Any], ctx: Any) -> tuple[dict[str, Any], bytes]:
    """Hand back CC + PK + EvalMult + EvalRotation bytes for RP server /init."""
    cc_b = serialize_to_bytes(ctx.crypto_context)
    pk_b = serialize_to_bytes(ctx.public_key)
    mult_b = serialize_eval_mult_key()
    rot_b = serialize_eval_rotation_keys()
    return (
        {
            "status": "ok",
            "cc_len": len(cc_b),
            "pk_len": len(pk_b),
            "mult_len": len(mult_b),
            "rot_len": len(rot_b),
        },
        cc_b + pk_b + mult_b + rot_b,
    )


def _handle_embed_and_encrypt(
    header: dict[str, Any], blob: bytes, engine: EnclaveEngine, ctx: Any,
) -> tuple[dict[str, Any], bytes]:
    """Run ONNX inference and CKKS encrypt; return ciphertext bytes."""
    shape = header.get("shape")
    dtype = header.get("dtype", "float32")
    if not isinstance(shape, list) or len(shape) != 2:
        raise ProtocolError(f"embed_and_encrypt requires shape=[n, k], got {shape}")
    arr = np.frombuffer(blob, dtype=np.dtype(dtype)).reshape(shape)

    t0 = time.perf_counter()
    embedding = engine.compute_embedding(arr)
    t1 = time.perf_counter()
    ct = ctx.encrypt(embedding.astype(np.float64))
    t2 = time.perf_counter()
    ct_bytes = serialize_to_bytes(ct)
    t3 = time.perf_counter()

    return (
        {
            "status": "ok",
            "inference_ms": (t1 - t0) * 1000.0,
            "encrypt_ms": (t2 - t1) * 1000.0,
            "serialize_ms": (t3 - t2) * 1000.0,
            "embedding_dim": int(embedding.size),
            "embedding_l2": float(np.linalg.norm(embedding)),
            "ct_len": len(ct_bytes),
        },
        ct_bytes,
    )


def _handle_fused_embed_and_encrypt(
    header: dict[str, Any], blob: bytes, fused_engine: Any, ctx: Any,
) -> tuple[dict[str, Any], bytes]:
    """Run the N tablet ONNX encoders, fuse, and CKKS encrypt the fused vector.

    The request blob carries the ordered per-modality feature arrays
    concatenated; the header lists ``modalities`` (ordered names) and
    ``shapes`` (one ``[n, k]`` per modality). The fused embedding enters the
    same CKKS pipeline as the keystroke path; for an N*128-d fused vector VM 2's
    distance rotation-sum needs rotation keys up to shift N*128//2, which the
    enclave context is sized for at boot (see ``_load_components``).

    A legacy 2-modal request (header ``ks_shape`` + ``accel_shape`` instead of
    ``modalities`` / ``shapes``) is still accepted for back-compat.

    ``zero_modalities`` (optional header, list[str]) names modalities the engine
    must substitute with a zero block instead of embedding. The request carries
    ONLY the present (non-zeroed) modalities in ``modalities``/``shapes`` and the
    blob, so the blob-length check validates against the present shapes only.
    This produces the touch-zeroed 3-modal ciphertext (fused dim unchanged, the
    zeroed block == 0) for the passive/continuous fallback.
    """
    names = header.get("modalities")
    shapes = header.get("shapes")
    dtype = header.get("dtype", "float32")
    zero_modalities = header.get("zero_modalities") or []
    if not isinstance(zero_modalities, list):
        raise ProtocolError(
            f"fused_embed_and_encrypt zero_modalities must be a list, got "
            f"{type(zero_modalities).__name__}"
        )
    if names is None and shapes is None:
        # Back-compat: legacy 2-modal header (keystroke bytes then accel bytes).
        ks_shape = header.get("ks_shape")
        accel_shape = header.get("accel_shape")
        if not (isinstance(ks_shape, list) and len(ks_shape) == 2):
            raise ProtocolError(
                f"fused_embed_and_encrypt requires ks_shape=[n, k], got {ks_shape}"
            )
        if not (isinstance(accel_shape, list) and len(accel_shape) == 2):
            raise ProtocolError(
                f"fused_embed_and_encrypt requires accel_shape=[m, j], got {accel_shape}"
            )
        names = ["keystroke", "accel"]
        shapes = [ks_shape, accel_shape]
    if not (
        isinstance(names, list) and isinstance(shapes, list)
        and len(names) == len(shapes) and len(names) >= 1
    ):
        raise ProtocolError(
            "fused_embed_and_encrypt requires matching non-empty modalities/"
            f"shapes lists, got modalities={names} shapes={shapes}"
        )
    np_dtype = np.dtype(dtype)
    sizes: list[int] = []
    for name, shape in zip(names, shapes):
        if not (isinstance(shape, list) and len(shape) == 2):
            raise ProtocolError(
                f"fused_embed_and_encrypt shape for {name!r} must be [n, k], "
                f"got {shape}"
            )
        sizes.append(int(shape[0]) * int(shape[1]) * np_dtype.itemsize)
    if sum(sizes) != len(blob):
        raise ProtocolError(
            f"fused_embed_and_encrypt blob len {len(blob)} != "
            f"sum of modality byte sizes {sum(sizes)}"
        )
    feats: dict[str, np.ndarray] = {}
    offset = 0
    for name, shape, nbytes in zip(names, shapes, sizes):
        feats[name] = np.frombuffer(
            blob[offset:offset + nbytes], dtype=np_dtype,
        ).reshape(shape)
        offset += nbytes

    t0 = time.perf_counter()
    embedding = fused_engine.compute_fused_embedding(
        feats, zero_modalities=zero_modalities,
    )
    t1 = time.perf_counter()
    ct = ctx.encrypt(embedding.astype(np.float64))
    t2 = time.perf_counter()
    ct_bytes = serialize_to_bytes(ct)
    t3 = time.perf_counter()

    return (
        {
            "status": "ok",
            "inference_ms": (t1 - t0) * 1000.0,
            "encrypt_ms": (t2 - t1) * 1000.0,
            "serialize_ms": (t3 - t2) * 1000.0,
            "embedding_dim": int(embedding.size),
            "embedding_l2": float(np.linalg.norm(embedding)),
            "ct_len": len(ct_bytes),
            "zero_modalities": list(zero_modalities),
        },
        ct_bytes,
    )


def _handle_decrypt_and_judge(
    header: dict[str, Any], blob: bytes, judge: ThresholdJudge,
    fido_cred: FidoCredential,
) -> tuple[dict[str, Any], bytes]:
    """Decrypt ct_dist with SK, compare to threshold, optionally sign.

    When the caller passes ``nonce_hex`` (64 hex chars = 32 bytes) in
    the header, also produce a FIDO2 two-step signature over
    (verdict || nonce || sha256(ct_dist)) using PrivK_FIDO. The DER
    signature goes back in the response blob. The RP server (VM 2)
    verifies it via the pre-registered PubK_FIDO.
    """
    t0 = time.perf_counter()
    ct_dist = deserialize_ciphertext(blob)
    t1 = time.perf_counter()
    result = judge.judge(ct_dist)
    t2 = time.perf_counter()

    resp: dict[str, Any] = {
        "status": "ok",
        "passed": bool(result.passed),
        "distance_squared": float(result.distance_squared),
        "threshold": float(judge.threshold),
        "deserialize_ms": (t1 - t0) * 1000.0,
        "decrypt_judge_ms": (t2 - t1) * 1000.0,
    }
    sig_bytes = b""
    nonce_hex = header.get("nonce_hex")
    if nonce_hex:
        try:
            nonce = bytes.fromhex(nonce_hex)
        except ValueError as e:
            raise ProtocolError(f"nonce_hex parse: {e}") from e
        t3 = time.perf_counter()
        sig_bytes = fido_cred.sign_assertion(
            verdict=bool(result.passed), nonce=nonce, ct_dist_bytes=blob,
            user_id=str(header.get("user_id", "")),
        )
        resp["fido_sign_ms"] = (time.perf_counter() - t3) * 1000.0
        resp["signature_len"] = len(sig_bytes)
    return resp, sig_bytes


def _handle_decrypt_and_judge_masked(
    header: dict[str, Any], blob: bytes, ctx: Any, fido_cred: FidoCredential,
) -> tuple[dict[str, Any], bytes]:
    """Masked Dist² vs masked threshold compare (distance-oracle defense).

    Wire layout: blob = ct_dist_bytes || ct_threshold_bytes, with
    ct_dist_len in the header to split. The enclave decrypts BOTH
    ciphertexts and compares slot 0 of each — both have been masked
    by the same r_n on VM 2, so the comparison is preserved:
        (Dist² + r_n) < (τ + r_n)  ↔  Dist² < τ
    The enclave never holds r_n alone or the actual Dist² in plain.
    The decrypted "scalar" is just (Dist² + r_n), uniform-looking
    noise from any side-channel attacker's point of view.

    When `nonce_hex` is in the header, also produces a FIDO2
    signature over (verdict || nonce || sha256(ct_dist_bytes_input))
    so the RP server can still verify the enclave really computed
    this verdict. The bound ct_dist here is the MASKED one — VM 2
    can replay the same (masked_dist, masked_threshold) tuple but
    cannot forge a different verdict.
    """
    ct_dist_len = int(header.get("ct_dist_len", 0))
    if ct_dist_len <= 0 or ct_dist_len >= len(blob):
        raise ProtocolError(
            f"decrypt_and_judge_masked: ct_dist_len={ct_dist_len} "
            f"out of range for blob len {len(blob)}"
        )
    ct_dist_bytes = blob[:ct_dist_len]
    ct_threshold_bytes = blob[ct_dist_len:]

    t0 = time.perf_counter()
    ct_dist = deserialize_ciphertext(ct_dist_bytes)
    ct_threshold = deserialize_ciphertext(ct_threshold_bytes)
    t1 = time.perf_counter()

    # Decrypt both. ctx.decrypt returns the full ring of plaintext
    # values; slot 0 of the diff² output is where the sum-reduced
    # Dist² lives. Same slot on the threshold ciphertext (VM 2 put
    # τ+r_n at slot 0, zero pad in the rest).
    pt_dist = np.asarray(ctx.decrypt(ct_dist))
    pt_threshold = np.asarray(ctx.decrypt(ct_threshold))
    t2 = time.perf_counter()

    masked_dist = float(pt_dist[0])
    masked_threshold = float(pt_threshold[0])
    passed = masked_dist < masked_threshold
    t3 = time.perf_counter()

    # verdict-only: the decrypted masked scalars are NOT returned -- the
    # host must learn nothing but the verdict.
    resp: dict[str, Any] = {
        "status": "ok",
        "passed": bool(passed),
        "deserialize_ms": (t1 - t0) * 1000.0,
        "decrypt_ms": (t2 - t1) * 1000.0,
        "compare_ms": (t3 - t2) * 1000.0,
    }

    sig_bytes = b""
    nonce_hex = header.get("nonce_hex")
    if nonce_hex:
        try:
            nonce = bytes.fromhex(nonce_hex)
        except ValueError as e:
            raise ProtocolError(f"nonce_hex parse: {e}") from e
        t_sig = time.perf_counter()
        # Bind the signature to the MASKED ct_dist bytes — those are
        # what VM 2 produced and what the RP server can independently
        # re-hash. r_n is fresh per cycle so replay is precluded.
        sig_bytes = fido_cred.sign_assertion(
            verdict=bool(passed), nonce=nonce, ct_dist_bytes=ct_dist_bytes,
            user_id=str(header.get("user_id", "")),
        )
        resp["fido_sign_ms"] = (time.perf_counter() - t_sig) * 1000.0
        resp["signature_len"] = len(sig_bytes)

    return resp, sig_bytes


def _handle_get_compare_schemes(
    _header: dict[str, Any], schemes: tuple[Any, Any],
) -> tuple[dict[str, Any], bytes]:
    """Hand the server (VM 2) the PUBLIC Paillier/DGK schemes (no secret keys),
    once at startup, so it can encrypt y = round(tau*2^k) + r. The enclave keeps
    the secret keys; only the public schemes leave."""
    pub_paillier, pub_dgk = sc.derive_initiator_schemes(*schemes)
    blob = serialize_public_schemes(pub_paillier, pub_dgk)
    return {"status": "ok", "schemes_len": len(blob)}, blob


def _handle_compare_init(
    header: dict[str, Any], blob: bytes, ctx: Any, fido_cred: FidoCredential,
    schemes: tuple[Any, Any], sessions: dict[int, dict[str, Any]],
) -> tuple[dict[str, Any], bytes]:
    """Solution 2 (C1 fix), enclave KeyHolder half, step 1.

    The blob is the server's blinded distance ciphertext Enc(Dist² + r/2^k).
    The enclave decrypts ONLY the blinded share d = round(slot0 * 2^k) =
    round(Dist²*2^k) + r — it never holds the bare margin Dist² - τ (this is
    what closes C1). It then starts its half of the 2-party comparison and
    returns the first message batch; the host relays it to the server (VM 2),
    which holds y = round(τ*2^k) + r. The Paillier/DGK keypairs were generated
    ONCE at boot (``schemes``) and are reused, so no per-cycle keygen.

    The comparison runs across several ``compare_round`` ops on this one
    connection; per-session state lives in ``sessions`` keyed by ``session_id``.
    """
    session_id = int(header["session_id"])
    nonce_hex = header.get("nonce_hex")
    if session_id in sessions:
        raise ProtocolError(f"compare_init: session {session_id} already active")

    t0 = time.perf_counter()
    pt = np.asarray(ctx.decrypt(deserialize_ciphertext(blob)))
    d_share = sc.recover_share(float(pt[0]), k=sc.DEFAULT_K)
    t1 = time.perf_counter()

    l_bits = sc.comparison_bit_length()
    scheme_paillier, scheme_dgk = schemes
    session = RelaySession(lambda comm: sc.keyholder_compare(
        comm, l_bits=l_bits, d_share=d_share,
        scheme_paillier=scheme_paillier, scheme_dgk=scheme_dgk,
        other_party="server", session_id=1,
    ))
    session.start()
    batch = session.pump()
    sessions[session_id] = {
        "session": session,
        "nonce_hex": nonce_hex,
        "user_id": header.get("user_id", ""),  # S5: bind verdict to this user
        "ct_bound": blob,            # bind the FIDO signature to this ciphertext
    }
    resp = {
        "status": "ok",
        "session_id": session_id,
        "done": session.done,
        "decrypt_share_ms": (t1 - t0) * 1000.0,
    }
    return resp, encode_batch(batch)


def _handle_compare_round(
    header: dict[str, Any], blob: bytes, fido_cred: FidoCredential,
    sessions: dict[int, dict[str, Any]],
) -> tuple[dict[str, Any], bytes]:
    """Solution 2 enclave KeyHolder half, steps 2..n.

    Delivers the server's relayed message batch into the suspended comparison
    coroutine, advances it, and returns the enclave's next batch. When the
    coroutine completes, the enclave has decrypted the verdict bit; it signs
    (verdict ‖ nonce ‖ sha256(ct_bound)) with the FIDO key and returns the
    verdict + signature, then clears the session. Only the verdict bit ever
    leaves the enclave (C1 closed)."""
    session_id = int(header["session_id"])
    rec = sessions.get(session_id)
    if rec is None:
        raise ProtocolError(
            f"compare_round: unknown session {session_id} "
            "(a dropped connection loses session state; restart the comparison)"
        )
    session: RelaySession = rec["session"]
    session.deliver(decode_batch(blob))
    batch = session.pump()

    if not session.done:
        return {"status": "ok", "session_id": session_id, "done": False}, encode_batch(batch)

    # comparison finished: the enclave holds the cleartext verdict bit
    try:
        verdict = int(session.result())
    finally:
        sessions.pop(session_id, None)

    resp: dict[str, Any] = {
        "status": "ok",
        "session_id": session_id,
        "done": True,
        "passed": bool(verdict),
    }
    sig_bytes = b""
    nonce_hex = rec.get("nonce_hex")
    if nonce_hex:
        try:
            nonce = bytes.fromhex(nonce_hex)
        except ValueError as e:
            raise ProtocolError(f"nonce_hex parse: {e}") from e
        t_sig = time.perf_counter()
        sig_bytes = fido_cred.sign_assertion(
            verdict=bool(verdict), nonce=nonce, ct_dist_bytes=rec["ct_bound"],
            user_id=str(rec.get("user_id", "")),
        )
        resp["fido_sign_ms"] = (time.perf_counter() - t_sig) * 1000.0
        resp["signature_len"] = len(sig_bytes)
    return resp, sig_bytes


def _handle_get_fido_pubkey(
    _header: dict[str, Any], fido_cred: FidoCredential,
) -> tuple[dict[str, Any], bytes]:
    """Hand back the FIDO public key (DER-encoded SubjectPublicKeyInfo).

    RP server (VM 2) stores this on /fido/register; reuses it on
    /fido/verify to validate the signature returned by
    decrypt_and_judge.
    """
    pub_der = fido_cred.public_der()
    return ({"status": "ok", "pubkey_len": len(pub_der)}, pub_der)


def _build_quote_report_data(bind_value: bytes, fido_pubkey_der: bytes) -> bytes:
    """64-byte report_data = sha256(bound value) ‖ zero_padding[32].

    ``bind_value`` is the value the quote should commit to. When empty,
    it defaults to the FIDO public key (the legacy binding used by the
    browser badge + /fido/register-attested). VM 1 passes the serialized
    CKKS public key here when fetching a quote for attested /init,
    so VM 2 can confirm the key bundle came from this enclave.
    """
    bound = bind_value if bind_value else fido_pubkey_der
    report_data = hashlib.sha256(bound).digest() + b"\x00" * 32
    assert len(report_data) == 64
    return report_data


def _handle_get_quote(
    _header: dict[str, Any], blob: bytes, fido_cred: FidoCredential,
) -> tuple[dict[str, Any], bytes]:
    """Produce a Gramine DCAP quote bound to a caller-chosen value.

    Report data layout (64 bytes total):
        sha256(bound value) ‖ zero_padding[32]

    The bound value is the request blob when non-empty (VM 1 sends the
    CKKS public key for attested /init), otherwise the enclave's FIDO
    public key (the browser verifies the quote via Azure Attestation
    Service and checks the binding against /fido/register). Either way
    the same enclave that produced the quote also holds the secret key
    and produces the assertion signatures.
    """
    report_data = _build_quote_report_data(blob, fido_cred.public_der())

    t0 = time.perf_counter()
    # Gramine SGX exposes /dev/attestation/* pseudo-files when the
    # manifest declares sgx.remote_attestation = "dcap". The flow is:
    #   1. write 64-byte report_data to user_report_data
    #   2. read back the ECDSA quote from quote
    with open("/dev/attestation/user_report_data", "wb") as f:
        f.write(report_data)
    with open("/dev/attestation/quote", "rb") as f:
        quote_bytes = f.read()
    quote_ms = (time.perf_counter() - t0) * 1000.0

    return (
        {
            "status": "ok",
            "quote_len": len(quote_bytes),
            "report_data_len": len(report_data),
            "quote_ms": quote_ms,
        },
        report_data + quote_bytes,
    )


def _handle_health(_header: dict[str, Any], summary: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
    return ({"status": "ok", **summary}, b"")


def _serve_one_client(
    conn: socket.socket,
    engine: EnclaveEngine,
    ctx: Any,
    judge: ThresholdJudge,
    fido_cred: FidoCredential,
    summary: dict[str, Any],
    fused_engine: Any = None,
    compare_schemes: tuple[Any, Any] | None = None,
) -> None:
    """Dispatch loop for a single connected client."""
    # Per-connection Solution 2 comparison sessions (the worker serves one client
    # at a time, so a plain dict keyed by session_id is enough). A dropped
    # connection discards these; compare_round on a missing session errors so the
    # host restarts the comparison rather than producing a wrong verdict.
    compare_sessions: dict[int, dict[str, Any]] = {}
    while True:
        try:
            header, blob = recv_request(conn)
        except ProtocolError as e:
            # Includes the normal "socket closed" condition.
            print(f"[worker] client gone: {e}", flush=True)
            return

        op = header["op"]
        try:
            if op == "health":
                resp_header, resp_blob = _handle_health(header, summary)
            elif op == "get_public_bundle":
                resp_header, resp_blob = _handle_get_public_bundle(header, ctx)
            elif op == "get_fido_pubkey":
                resp_header, resp_blob = _handle_get_fido_pubkey(
                    header, fido_cred,
                )
            elif op == "get_quote":
                resp_header, resp_blob = _handle_get_quote(header, blob, fido_cred)
            elif op == "embed_and_encrypt":
                resp_header, resp_blob = _handle_embed_and_encrypt(
                    header, blob, engine, ctx,
                )
            elif op == "fused_embed_and_encrypt":
                if fused_engine is None:
                    send_error(
                        conn,
                        "fused_embed_and_encrypt: mobile fused engine not "
                        "configured (no enclave.mobile block)",
                    )
                    continue
                resp_header, resp_blob = _handle_fused_embed_and_encrypt(
                    header, blob, fused_engine, ctx,
                )
            elif op == "decrypt_and_judge":
                resp_header, resp_blob = _handle_decrypt_and_judge(
                    header, blob, judge, fido_cred,
                )
            elif op == "decrypt_and_judge_masked":
                resp_header, resp_blob = _handle_decrypt_and_judge_masked(
                    header, blob, ctx, fido_cred,
                )
            elif op == "get_compare_schemes":
                if compare_schemes is None:
                    send_error(conn, "get_compare_schemes: schemes not provisioned")
                    continue
                resp_header, resp_blob = _handle_get_compare_schemes(
                    header, compare_schemes,
                )
            elif op == "compare_init":
                if compare_schemes is None:
                    send_error(conn, "compare_init: secure-compare schemes not provisioned")
                    continue
                resp_header, resp_blob = _handle_compare_init(
                    header, blob, ctx, fido_cred, compare_schemes, compare_sessions,
                )
            elif op == "compare_round":
                resp_header, resp_blob = _handle_compare_round(
                    header, blob, fido_cred, compare_sessions,
                )
            elif op == "provision_trivium_key":
                resp_header, resp_blob = _handle_provision_trivium_key(header)
            elif op == "trivium_recover_and_encrypt":
                resp_header, resp_blob = _handle_trivium_recover_and_encrypt(
                    header, blob, ctx,
                )
            else:
                send_error(conn, f"unknown op {op!r}")
                continue
        except Exception as e:  # noqa: BLE001 - per-op error isolation
            send_error(conn, f"{type(e).__name__}: {e}")
            continue

        send_response(conn, resp_header, resp_blob)


def main() -> int:
    print("===========================================================", flush=True)
    print("  FHE-FIDO-Bio · enclave worker", flush=True)
    print("===========================================================", flush=True)
    print(f"  REPO_ROOT  = {REPO_ROOT}", flush=True)
    print(f"  config     = {_resolve_config_path()}", flush=True)
    host, port = _resolve_listen_addr()
    print(f"  listen     = {host}:{port}", flush=True)

    t0 = time.perf_counter()
    engine, ctx, judge, fido_cred, fused_engine, summary = _load_components()
    print(
        f"[ok] components loaded in {(time.perf_counter() - t0) * 1000:.1f} ms",
        flush=True,
    )
    print(f"     summary = {json.dumps(summary, default=str)}", flush=True)

    # Solution 2 (C1 fix): generate the Paillier/DGK comparison keypairs ONCE at
    # boot and reuse them across every authenticate cycle (per-cycle keygen would
    # dominate latency). At the deploy parameters this was about 0.65 s
    # on the Azure DCsv3 deployment; the actual keygen_ms is logged at startup.
    t_kg = time.perf_counter()
    compare_schemes = sc.generate_keyholder_schemes()
    summary["secure_compare"] = {
        "enabled": True,
        "key_length_paillier": sc.DEPLOY_KEY_LENGTH_PAILLIER,
        "n_bits_dgk": sc.DEPLOY_N_BITS_DGK,
        "l_bits": sc.comparison_bit_length(),
        "keygen_ms": (time.perf_counter() - t_kg) * 1000.0,
    }
    print(
        f"[ok] secure-compare schemes ready in "
        f"{summary['secure_compare']['keygen_ms']:.0f} ms "
        f"(Paillier-{sc.DEPLOY_KEY_LENGTH_PAILLIER}/DGK-{sc.DEPLOY_N_BITS_DGK})",
        flush=True,
    )

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(1)
    print(f"[ok] bound, listening on {host}:{port}", flush=True)

    def _cleanup(*_: Any) -> None:
        print("[worker] shutting down", flush=True)
        sys.exit(0)

    signal.signal(signal.SIGTERM, _cleanup)
    signal.signal(signal.SIGINT, _cleanup)

    while True:
        conn, peer = srv.accept()
        print(f"[worker] client connected from {peer}", flush=True)
        try:
            _serve_one_client(
                conn, engine, ctx, judge, fido_cred, summary, fused_engine,
                compare_schemes,
            )
        finally:
            try:
                conn.close()
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
