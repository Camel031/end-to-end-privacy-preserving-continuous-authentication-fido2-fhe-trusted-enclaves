"""M3 Phase-C: per-user Trivium key sealed inside the enclave.

The per-user 80-bit Trivium key is generated in-enclave at enrollment and
written to the Gramine MRSIGNER-encrypted mount (``keys_dir`` is ``/sealed`` in
production), so the untrusted host never holds the key. A durable monotonic IV
high-water mark is sealed alongside, which replaces the process-local
``_seen_trivium_iv`` reuse guard for the sealed path: a worker restart no longer
resets replay protection, and an IV that does not strictly advance is rejected.

This module is pure filesystem + bytes; the confidentiality comes from the
mount being MRSIGNER-encrypted in production. On a dev box the same files are
plaintext, so unit tests can exercise the logic without SGX.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from src.transcipher.trivium import TRIVIUM_IV_BYTES, TRIVIUM_KEY_BYTES

_SUBDIR = "trivium"


def _safe_name(user_id: str) -> str:
    """A filesystem-safe, collision-resistant stem for a user id.

    ``user_id`` can contain ``::`` (the mobile remote-id prefix) and other
    characters; hashing avoids path traversal and keeps a fixed shape.
    """
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:32]


def _paths(keys_dir: Path | str, user_id: str) -> tuple[Path, Path, Path]:
    d = Path(keys_dir) / _SUBDIR
    stem = _safe_name(user_id)
    return d, d / f"{stem}.key", d / f"{stem}.iv"


def _seal_write(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` the way the CKKS key store does.

    Gramine 1.9's encrypted FS rejects the ``O_TRUNC`` that
    ``Path.write_bytes`` implies on an existing file; unlink +
    ``O_WRONLY|O_CREAT`` sidesteps that and works on a plain FS too.
    """
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def generate_and_seal_key(keys_dir: Path | str, user_id: str) -> bytes:
    """Generate a fresh 80-bit Trivium key for ``user_id``, seal it, and
    reset the IV high-water mark to zero. Returns the raw key so the caller
    can wrap it back to the enrolling client (it is never returned in clear
    to the host)."""
    d, key_path, iv_path = _paths(keys_dir, user_id)
    d.mkdir(parents=True, exist_ok=True)
    key = os.urandom(TRIVIUM_KEY_BYTES)
    _seal_write(key_path, key)
    _seal_write(iv_path, b"\x00" * TRIVIUM_IV_BYTES)
    return key


def load_sealed_key(keys_dir: Path | str, user_id: str) -> bytes | None:
    """Return the sealed per-user key, or ``None`` if the user was never
    provisioned (the caller then falls back or rejects)."""
    _, key_path, _ = _paths(keys_dir, user_id)
    if not key_path.exists():
        return None
    data = key_path.read_bytes()
    return data if len(data) == TRIVIUM_KEY_BYTES else None


def check_and_advance_iv(keys_dir: Path | str, user_id: str, iv: bytes) -> None:
    """Enforce a strictly monotonic IV per user, durably.

    ``iv`` is the 10-byte Trivium IV interpreted as an 80-bit big-endian
    counter. The sealed high-water mark must be strictly less than ``iv``;
    otherwise the call raises (replay or reuse). On success the high-water
    mark is advanced and sealed, so the guard survives a worker restart.
    """
    if len(iv) != TRIVIUM_IV_BYTES:
        raise ValueError(
            f"iv must be {TRIVIUM_IV_BYTES} bytes, got {len(iv)}"
        )
    _, _, iv_path = _paths(keys_dir, user_id)
    last = b"\x00" * TRIVIUM_IV_BYTES
    if iv_path.exists():
        raw = iv_path.read_bytes()
        if len(raw) == TRIVIUM_IV_BYTES:
            last = raw
    if int.from_bytes(iv, "big") <= int.from_bytes(last, "big"):
        raise ValueError(
            "trivium IV not strictly monotonic (replay or reuse of a sealed "
            f"per-user key): {iv.hex()} <= {last.hex()}"
        )
    _seal_write(iv_path, iv)
