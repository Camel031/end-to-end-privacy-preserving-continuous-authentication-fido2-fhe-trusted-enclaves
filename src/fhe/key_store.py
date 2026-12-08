"""Persist and reload a CKKSContext to disk so the secret key, public
key, and eval keys survive across process restarts.

Layout
------
A keys_dir contains:

    crypto_context.bin    serialized CryptoContext (BINARY)
    public_key.bin        serialized PublicKey
    secret_key.bin        serialized PrivateKey (SENSITIVE)
    eval_mult.bin         openfhe global EvalMult registry
    eval_rot.bin          openfhe global EvalAutomorphism (rotation) registry
    meta.json             { poly_degree, scale_bits, security_level,
                            created_at, version, fingerprint }

The `fingerprint` is a SHA-256 of the public key bytes; it lets VM 2
verify on /init that the key material is the same one that produced
the templates it already holds.

Secret-key sealing
------------------
``secret_key.bin`` is the only sensitive file (the public key, eval
keys and crypto context are shipped to VM 2 in the clear, so encrypting
them at rest buys nothing). ``save_keys`` / ``load_keys`` / ``load_or_create``
take an optional ``sealed_dir``: when set, only the secret key is
written there. On the SGX deployment that directory is the Gramine
encrypted mount ``/sealed`` (``key_name = "_sgx_mrsigner"``), whose key
is derived inside the enclave via SGX EGETKEY (KEYNAME=SEAL,
KEYPOLICY=MRSIGNER) — so the host OS sees only ciphertext and no DCAP
secret provisioning is required. The deployment config currently points
the whole ``keys_dir`` at ``/sealed``; the ``sealed_dir`` split lets a
deployment instead keep the public material on a plain path and seal
just the secret key. With ``sealed_dir`` unset the secret key lands in
``keys_dir`` as a plain blob, which seals nothing — that mode MUST sit
on an OS-protected path on a trusted host. The MRSIGNER at-rest
encryption itself is provided and verified by Gramine on the SGX VM,
not by this module.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import openfhe

from src.fhe.ckks_context import CKKSContext, create_ckks_context
from src.fhe.serialization import (
    deserialize_crypto_context,
    deserialize_eval_mult_key,
    deserialize_eval_rotation_keys,
    deserialize_public_key,
    deserialize_secret_key,
    serialize_eval_mult_key,
    serialize_eval_rotation_keys,
    serialize_to_bytes,
)


CURRENT_VERSION = 1


@dataclass
class LoadedKeys:
    """Result of `load_keys`: the rehydrated context plus its fingerprint."""

    ctx: CKKSContext
    fingerprint: str
    meta: dict[str, Any]


def _pk_fingerprint(pk_bytes: bytes) -> str:
    return hashlib.sha256(pk_bytes).hexdigest()


def save_keys(
    ctx: CKKSContext,
    keys_dir: Path,
    *,
    poly_degree: int,
    scale_bits: int,
    security_level: int,
    sealed_dir: Path | None = None,
) -> str:
    """Serialize the full CryptoContext + key bundle into ``keys_dir``.

    When ``sealed_dir`` is given, only ``secret_key.bin`` is written
    there instead of into ``keys_dir`` -- it is the single sensitive
    file. On the SGX deployment ``sealed_dir`` is the Gramine encrypted
    mount (``/sealed``), so the secret key is sealed to MRSIGNER while
    the public key / eval keys / crypto context stay plain (they are
    shipped to VM 2 in the clear anyway). With ``sealed_dir=None`` the
    secret key lands in ``keys_dir`` exactly as before -- this default
    does NOT seal anything and must not be presented as if it did.

    Returns the public-key fingerprint, which the caller can stash so
    that subsequent /init calls to VM 2 can prove "same keys, don't
    wipe templates".
    """
    keys_dir.mkdir(parents=True, exist_ok=True)
    sk_dir = sealed_dir if sealed_dir is not None else keys_dir
    sk_dir.mkdir(parents=True, exist_ok=True)

    cc_bytes = serialize_to_bytes(ctx.crypto_context)
    pk_bytes = serialize_to_bytes(ctx.public_key)
    sk_bytes = serialize_to_bytes(ctx.secret_key)
    mult_bytes = serialize_eval_mult_key()
    rot_bytes = serialize_eval_rotation_keys()

    # secret_key.bin goes to sk_dir (the Gramine MRSIGNER-encrypted
    # mount in production); the rest stay in keys_dir.
    # Gramine 1.9's encrypted FS doesn't accept the O_TRUNC that
    # Path.write_bytes() implies on an existing file; unlink +
    # O_WRONLY|O_CREAT sidesteps that and works for the plain path too.
    sk_path = sk_dir / "secret_key.bin"
    for path, payload in (
        (keys_dir / "crypto_context.bin", cc_bytes),
        (keys_dir / "public_key.bin", pk_bytes),
        (sk_path, sk_bytes),
        (keys_dir / "eval_mult.bin", mult_bytes),
        (keys_dir / "eval_rot.bin", rot_bytes),
    ):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT, 0o600)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)

    fingerprint = _pk_fingerprint(pk_bytes)
    meta = {
        "version": CURRENT_VERSION,
        "poly_degree": poly_degree,
        "scale_bits": scale_bits,
        "security_level": security_level,
        "created_at": time.time(),
        "fingerprint": fingerprint,
    }
    (keys_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    # Tighten permissions on the secret-key file. Best-effort: chmod
    # may fail on filesystems like FAT but the SGX path will be ext4.
    try:
        sk_path.chmod(0o600)
    except OSError:
        pass

    return fingerprint


def load_keys(
    keys_dir: Path,
    *,
    expected_poly_degree: int,
    expected_scale_bits: int,
    expected_security_level: int,
    sealed_dir: Path | None = None,
) -> LoadedKeys | None:
    """Reload a previously saved CKKSContext from disk.

    Returns ``None`` (and the caller should generate fresh keys) when:
      - keys_dir doesn't exist
      - meta.json is missing or malformed
      - any of the .bin files is missing
      - the stored CKKS parameters don't match the cfg expectations
        (a parameter change invalidates every ciphertext anyway, so
        loading old keys would produce garbage)
    """
    meta_path = keys_dir / "meta.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None

    if meta.get("version") != CURRENT_VERSION:
        return None
    if (
        meta.get("poly_degree") != expected_poly_degree
        or meta.get("scale_bits") != expected_scale_bits
        or meta.get("security_level") != expected_security_level
    ):
        return None

    sk_path = (sealed_dir if sealed_dir is not None else keys_dir) / "secret_key.bin"
    required = ["crypto_context.bin", "public_key.bin",
                "eval_mult.bin", "eval_rot.bin"]
    for name in required:
        if not (keys_dir / name).exists():
            return None
    if not sk_path.exists():
        return None

    cc_bytes = (keys_dir / "crypto_context.bin").read_bytes()
    pk_bytes = (keys_dir / "public_key.bin").read_bytes()
    sk_bytes = sk_path.read_bytes()
    mult_bytes = (keys_dir / "eval_mult.bin").read_bytes()
    rot_bytes = (keys_dir / "eval_rot.bin").read_bytes()

    cc = deserialize_crypto_context(cc_bytes)
    pk = deserialize_public_key(pk_bytes)
    sk = deserialize_secret_key(sk_bytes)

    # The EvalMult / EvalAutomorphism keys live in the openfhe global
    # registry keyed by the CryptoContext id. Their Deserialize* helpers
    # mutate that registry as a side effect; no return value is needed.
    deserialize_eval_mult_key(mult_bytes)
    deserialize_eval_rotation_keys(rot_bytes)

    ctx = CKKSContext(
        crypto_context=cc,
        public_key=pk,
        secret_key=sk,
        _scale=float(2 ** expected_scale_bits),
    )

    return LoadedKeys(
        ctx=ctx,
        fingerprint=meta.get("fingerprint", _pk_fingerprint(pk_bytes)),
        meta=meta,
    )


def load_or_create(
    keys_dir: Path | None,
    *,
    poly_degree: int,
    scale_bits: int,
    security_level: int,
    embedding_dim: int = 128,
    sealed_dir: Path | None = None,
) -> tuple[CKKSContext, bool, str | None]:
    """Either load keys from ``keys_dir`` or generate + persist fresh ones.

    Returns ``(ctx, loaded_from_disk, fingerprint)``.

    If ``keys_dir`` is ``None`` the context is ephemeral (no disk
    persistence) -- useful for tests and the local single-VM mode.
    """
    if keys_dir is not None:
        loaded = load_keys(
            keys_dir,
            expected_poly_degree=poly_degree,
            expected_scale_bits=scale_bits,
            expected_security_level=security_level,
            sealed_dir=sealed_dir,
        )
        if loaded is not None:
            return loaded.ctx, True, loaded.fingerprint

    # Generate fresh keys. KeyGen is randomised and produces a fresh
    # (sk, pk) pair on every call.
    ctx = create_ckks_context(
        poly_degree=poly_degree,
        scale_bits=scale_bits,
        security_level=security_level,
        embedding_dim=embedding_dim,
    )

    fingerprint: str | None = None
    if keys_dir is not None:
        fingerprint = save_keys(
            ctx,
            keys_dir,
            poly_degree=poly_degree,
            scale_bits=scale_bits,
            security_level=security_level,
            sealed_dir=sealed_dir,
        )

    return ctx, False, fingerprint
