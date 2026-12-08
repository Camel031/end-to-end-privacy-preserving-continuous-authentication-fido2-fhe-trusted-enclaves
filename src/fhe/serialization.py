"""Cross-process binary serialization helpers for OpenFHE objects.

openfhe-python 1.5 provides:
    - ``openfhe.Serialize(obj, BINARY) -> bytes`` (in-memory)
    - ``openfhe.SerializeToFile(path, obj, BINARY) -> bool`` (file)
But the deserialization counterparts only accept file paths
(``DeserializeCiphertext(path, BINARY)``), there is no in-memory
``Deserialize*(bytes, BINARY)`` variant. To ship objects across an
HTTP boundary we write to a temp file at each side.

Eval keys use a different API surface: they live in OpenFHE's global
context registry and are serialised via the standalone
``SerializeEvalMultKeyString`` / ``SerializeEvalAutomorphismKeyString``
functions which DO accept and return bytes directly.
"""
from __future__ import annotations

import os
import tempfile
from typing import Any, Callable

import openfhe


def serialize_to_bytes(obj: Any) -> bytes:
    """Serialise an openfhe object via a temp file and return its raw bytes."""
    fd, path = tempfile.mkstemp(suffix=".bin", prefix="openfhe_ser_")
    os.close(fd)
    try:
        ok = openfhe.SerializeToFile(path, obj, openfhe.BINARY)
        if not ok:
            raise RuntimeError(
                f"openfhe.SerializeToFile failed for {type(obj).__name__}"
            )
        with open(path, "rb") as f:
            return f.read()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def deserialize_from_bytes(blob: bytes, deserialize_fn: Callable) -> Any:
    """Generic helper: write `blob` to a temp file and call ``deserialize_fn``.

    `deserialize_fn` must follow the openfhe-python signature
    ``fn(path: str, sertype) -> (obj, ok: bool)``.
    """
    fd, path = tempfile.mkstemp(suffix=".bin", prefix="openfhe_des_")
    os.close(fd)
    try:
        with open(path, "wb") as f:
            f.write(blob)
        result = deserialize_fn(path, openfhe.BINARY)
        if not (isinstance(result, tuple) and len(result) == 2):
            raise RuntimeError(
                f"unexpected deserialize_fn return: {type(result).__name__}"
            )
        obj, ok = result
        if not ok or obj is None:
            raise RuntimeError(
                f"deserialize via {deserialize_fn.__name__} failed (ok={ok})"
            )
        return obj
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def deserialize_crypto_context(blob: bytes):
    return deserialize_from_bytes(blob, openfhe.DeserializeCryptoContext)


def deserialize_public_key(blob: bytes):
    return deserialize_from_bytes(blob, openfhe.DeserializePublicKey)


def deserialize_secret_key(blob: bytes):
    return deserialize_from_bytes(blob, openfhe.DeserializePrivateKey)


def deserialize_ciphertext(blob: bytes):
    return deserialize_from_bytes(blob, openfhe.DeserializeCiphertext)


def serialize_eval_mult_key() -> bytes:
    """Serialise the EvalMult key from the global registry to bytes."""
    return openfhe.SerializeEvalMultKeyString(openfhe.BINARY)


def deserialize_eval_mult_key(blob: bytes) -> None:
    """Load the EvalMult key into the global registry from bytes."""
    openfhe.DeserializeEvalMultKeyString(blob, openfhe.BINARY)


def serialize_eval_rotation_keys() -> bytes:
    """Serialise the EvalAutomorphism (rotation) keys to bytes."""
    return openfhe.SerializeEvalAutomorphismKeyString(openfhe.BINARY)


def deserialize_eval_rotation_keys(blob: bytes) -> None:
    """Load the EvalAutomorphism keys into the global registry from bytes."""
    openfhe.DeserializeEvalAutomorphismKeyString(blob, openfhe.BINARY)
