"""Trusted-side client for the remote FHE compute service.

`RemoteFHEServer` exposes the same interface as `src.fhe.fhe_server.FHEServer`
but proxies the encrypted distance² computation to a separate untrusted
process (e.g. on another Azure VM). Locally it owns the CryptoContext
plus the secret key, public key, and eval keys. Only the public key and
eval keys (plus encrypted templates and live queries) ever leave this
process.

Drop-in replacement for `FHEServer`:

    >>> srv = RemoteFHEServer.from_local_context(remote_url="http://fhe-server.internal:8001")
    >>> srv.enroll_user("alice", template_vec)
    >>> ct = srv.ctx.encrypt(live_vec)
    >>> ct_dist = srv.compute_distance("alice", ct)
    >>> judge.judge(ct_dist)  # uses srv.ctx for decryption
"""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import numpy as np
import requests

from src.fhe.ckks_context import CKKSContext
from src.fhe.key_store import load_or_create
from src.fhe.serialization import (
    deserialize_ciphertext,
    serialize_eval_mult_key,
    serialize_eval_rotation_keys,
    serialize_to_bytes,
)


class RemoteFHEServer:
    """Same interface as FHEServer; delegates compute_distance to a peer."""

    def __init__(
        self,
        ctx: CKKSContext,
        remote_url: str,
        *,
        timeout_s: float = 60.0,
        push_rotation_keys: bool = True,
        preserve_remote_templates: bool = False,
    ) -> None:
        self.ctx = ctx
        self.remote_url = remote_url.rstrip("/")
        self.timeout_s = timeout_s
        self.templates: dict[str, bool] = {}  # local "is enrolled" registry
        # Side-channel for the most recent remote /distance call: the VM 2
        # /distance handler reports its own compute time, and callers
        # (e.g. the streaming endpoint) read this to decompose VNet RTT
        # from in-enclave compute. Reset on every compute_distance call.
        self.last_remote_compute_ms: float | None = None
        self.keys_persisted: bool = preserve_remote_templates
        self._push_init(
            push_rotation_keys=push_rotation_keys,
            preserve_templates=preserve_remote_templates,
        )
        if preserve_remote_templates:
            # Keys were loaded from disk -- VM 2 was told to keep its
            # existing templates, so resync the local "is_enrolled"
            # registry from whatever VM 2 reports.
            self._sync_templates_from_remote()

    @classmethod
    def from_local_context(
        cls,
        remote_url: str,
        *,
        poly_degree: int = 16384,
        scale_bits: int = 40,
        security_level: int = 128,
        timeout_s: float = 60.0,
        keys_dir: str | Path | None = None,
    ) -> "RemoteFHEServer":
        """Construct a RemoteFHEServer with either ephemeral or persistent keys.

        When ``keys_dir`` is given, an existing key bundle at that path
        is loaded if present (so templates on VM 2 stay valid across a
        VM 1 restart); otherwise a fresh CKKSContext is generated and
        persisted there for next time.
        """
        ctx, loaded_from_disk, _fp = load_or_create(
            Path(keys_dir) if keys_dir else None,
            poly_degree=poly_degree,
            scale_bits=scale_bits,
            security_level=security_level,
        )
        return cls(
            ctx=ctx,
            remote_url=remote_url,
            timeout_s=timeout_s,
            preserve_remote_templates=loaded_from_disk,
        )

    def _push_init(
        self, *, push_rotation_keys: bool, preserve_templates: bool
    ) -> None:
        cc_b64 = base64.b64encode(serialize_to_bytes(self.ctx.crypto_context)).decode()
        pk_b64 = base64.b64encode(serialize_to_bytes(self.ctx.public_key)).decode()
        mult_b64 = base64.b64encode(serialize_eval_mult_key()).decode()
        payload: dict[str, Any] = {
            "cc_b64": cc_b64,
            "pk_b64": pk_b64,
            "eval_mult_b64": mult_b64,
            "preserve_templates": preserve_templates,
        }
        if push_rotation_keys:
            payload["eval_rot_b64"] = base64.b64encode(
                serialize_eval_rotation_keys()
            ).decode()
        r = requests.post(
            f"{self.remote_url}/init", json=payload, timeout=self.timeout_s,
        )
        r.raise_for_status()

    def _sync_templates_from_remote(self) -> None:
        """Pull the enrolled user list from VM 2 into ``self.templates``.

        Best-effort: a network failure here just leaves the local
        registry empty, which makes /users return [] until the next
        enroll call. We log no exception because the streaming endpoint
        already surfaces network problems on the actual hot path.
        """
        try:
            r = requests.get(
                f"{self.remote_url}/users", timeout=self.timeout_s,
            )
            r.raise_for_status()
            for user_id in r.json().get("users", []):
                self.templates[user_id] = True
        except requests.RequestException:
            pass

    def health(self) -> dict[str, Any]:
        r = requests.get(f"{self.remote_url}/health", timeout=self.timeout_s)
        r.raise_for_status()
        return r.json()

    def encrypt_template(self, template_vector: np.ndarray) -> Any:
        """Encrypt a plaintext template locally. Does not contact the remote."""
        return self.ctx.encrypt(np.asarray(template_vector, dtype=np.float64))

    def push_template(self, user_id: str, ct: Any) -> int:
        """Serialize a ciphertext template and POST it to the remote.

        Returns the number of bytes pushed (after base64 decoding) so the
        caller can surface ciphertext size in a progress UI.
        """
        ct_bytes = serialize_to_bytes(ct)
        ct_b64 = base64.b64encode(ct_bytes).decode()
        r = requests.post(
            f"{self.remote_url}/enroll",
            json={"user_id": user_id, "ct_b64": ct_b64},
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        self.templates[user_id] = True
        return len(ct_bytes)

    def enroll_user(self, user_id: str, template_vector: np.ndarray) -> None:
        ct = self.encrypt_template(template_vector)
        self.push_template(user_id, ct)

    def compute_distance(self, user_id: str, ct_live: Any) -> Any:
        if user_id not in self.templates:
            raise KeyError(f"User {user_id!r} is not enrolled")
        ct_b64 = base64.b64encode(serialize_to_bytes(ct_live)).decode()
        r = requests.post(
            f"{self.remote_url}/distance",
            json={"user_id": user_id, "ct_b64": ct_b64},
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        body = r.json()
        ct_dist = deserialize_ciphertext(base64.b64decode(body["ct_b64"]))
        # Pybind-wrapped Ciphertext objects don't accept arbitrary
        # attributes, so we stash the server-side timing on the
        # RemoteFHEServer instance instead.
        compute_ms = body.get("compute_ms")
        self.last_remote_compute_ms = (
            float(compute_ms) if compute_ms is not None else None
        )
        return ct_dist

    def delete_user(self, user_id: str) -> None:
        r = requests.delete(
            f"{self.remote_url}/templates/{user_id}", timeout=self.timeout_s,
        )
        if r.status_code not in (204, 404):
            r.raise_for_status()
        self.templates.pop(user_id, None)

    def reset(self) -> None:
        requests.post(f"{self.remote_url}/reset", timeout=self.timeout_s)
        self.templates.clear()
