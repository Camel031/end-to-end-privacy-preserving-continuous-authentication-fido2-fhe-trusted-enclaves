"""Host-side RPC client for the in-enclave worker.

The uvicorn process (Normal World) opens a long-lived TCP loopback
connection to the worker (SGX Enclave via Gramine) at startup and
routes every operation that the spec marks as TEE-resident through
this client. TCP loopback because Gramine's AF_UNIX sockets stay
inside the LibOS namespace and aren't reachable from the host. The
threading.Lock makes the client safe to share across uvicorn's worker
threads — each request acquires the lock for the duration of one
round-trip.
"""
from __future__ import annotations

import socket
import threading
from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np

from src.enclave.protocol import (
    ProtocolError,
    recv_response,
    send_request,
)


DEFAULT_ADDR = "127.0.0.1:17000"


def _parse_addr(addr: str) -> tuple[str, int]:
    if ":" not in addr:
        raise ValueError(f"address must be host:port, got {addr!r}")
    host, port_s = addr.rsplit(":", 1)
    return host, int(port_s)


class EnclaveClient:
    """Thread-safe synchronous RPC client to the enclave worker."""

    def __init__(
        self,
        addr: str = DEFAULT_ADDR,
        *,
        connect_timeout_s: float = 10.0,
        request_timeout_s: float = 30.0,
    ) -> None:
        self.addr = addr
        self._host, self._port = _parse_addr(addr)
        self.connect_timeout_s = connect_timeout_s
        self.request_timeout_s = request_timeout_s
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._connect()

    # ----- connection management -----

    def _connect(self) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(self.connect_timeout_s)
        s.connect((self._host, self._port))
        # Nagle is harmful for the small-then-large request pattern we
        # use (header packet immediately followed by binary blob).
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(self.request_timeout_s)
        self._sock = s

    def _ensure_connected(self) -> socket.socket:
        if self._sock is None:
            self._connect()
        assert self._sock is not None
        return self._sock

    def close(self) -> None:
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                finally:
                    self._sock = None

    def _exchange_locked(
        self, op: str, header_extra: dict[str, Any] | None = None, blob: bytes = b"",
    ) -> tuple[dict[str, Any], bytes]:
        """One round-trip; caller must already hold ``self._lock``."""
        try:
            sock = self._ensure_connected()
            send_request(sock, op, header_extra, blob)
            return recv_response(sock)
        except (BrokenPipeError, ConnectionResetError, ProtocolError) as e:
            # Worker may have restarted; drop the dead socket and
            # let the next call reconnect lazily.
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
            raise RuntimeError(
                f"enclave worker RPC failed ({op}): {e}"
            ) from e

    def _exchange(
        self, op: str, header_extra: dict[str, Any] | None = None, blob: bytes = b"",
    ) -> tuple[dict[str, Any], bytes]:
        with self._lock:
            return self._exchange_locked(op, header_extra, blob)

    # ----- operations -----

    def health(self) -> dict[str, Any]:
        header, _ = self._exchange("health")
        return header

    def get_public_bundle(self) -> dict[str, bytes]:
        """Pull CC + PK + EvalMult + EvalRotation bytes from the enclave.

        Returns a dict with keys ``cc``, ``pk``, ``mult``, ``rot``,
        each mapping to its serialized openfhe BINARY bytes.
        """
        header, blob = self._exchange("get_public_bundle")
        cc_len = int(header["cc_len"])
        pk_len = int(header["pk_len"])
        mult_len = int(header["mult_len"])
        rot_len = int(header["rot_len"])
        expected = cc_len + pk_len + mult_len + rot_len
        if len(blob) != expected:
            raise RuntimeError(
                f"get_public_bundle blob len {len(blob)} != "
                f"sum of declared lengths {expected}"
            )
        i = 0
        cc, i = blob[i : i + cc_len], i + cc_len
        pk, i = blob[i : i + pk_len], i + pk_len
        mult, i = blob[i : i + mult_len], i + mult_len
        rot, i = blob[i : i + rot_len], i + rot_len
        return {"cc": cc, "pk": pk, "mult": mult, "rot": rot}

    def embed_and_encrypt(
        self, keystrokes: np.ndarray,
    ) -> tuple[bytes, dict[str, Any]]:
        """Run ONNX inference + CKKS encrypt inside the enclave.

        Returns ``(ct_bytes, timing_dict)`` where ct_bytes is the
        serialized ciphertext and timing_dict carries the per-stage
        in-enclave timings reported by the worker.
        """
        arr = np.ascontiguousarray(keystrokes, dtype=np.float32)
        header_extra = {"shape": list(arr.shape), "dtype": "float32"}
        header, ct_bytes = self._exchange(
            "embed_and_encrypt", header_extra, arr.tobytes(),
        )
        if len(ct_bytes) != int(header["ct_len"]):
            raise RuntimeError(
                f"ct_bytes len {len(ct_bytes)} != header ct_len {header['ct_len']}"
            )
        return ct_bytes, header

    def fused_embed_and_encrypt(
        self,
        features: np.ndarray | dict[str, np.ndarray],
        accel_features: np.ndarray | None = None,
        *,
        zero_modalities: tuple[str, ...] | list[str] | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Run the N tablet ONNX encoders + concat-renormalise fusion + CKKS
        encrypt of the fused embedding, all inside the enclave.

        Two call forms:
          * N-modal: ``fused_embed_and_encrypt({name: features, ...})`` with an
            ORDERED mapping (fusion order); any number of modalities.
          * Legacy 2-modal: ``fused_embed_and_encrypt(ks_features, accel_features)``
            (kept for the historical keystroke+accel deploy and its tests).

        The request carries the ordered modality names + per-array shapes in the
        header and the raw feature bytes concatenated in modality order in the
        blob; the worker reassembles ``{name: array}`` and fuses in its
        configured order. Returns ``(ct_bytes, timing_dict)``. Mirrors
        ``embed_and_encrypt`` but for the multi-array fused request.

        ``zero_modalities`` names modalities the enclave must substitute with a
        zero block (touch-zeroed 3-modal fallback). Those modalities are NOT
        transmitted: only the present (non-zeroed) modalities go in the header +
        blob, and ``zero_modalities`` is forwarded so the worker keeps the fused
        layout with the named block == 0. Features for a zeroed modality are
        dropped here even if supplied (e.g. touch present at enrol but zeroed for
        the 3-modal template).
        """
        if accel_features is not None or not isinstance(features, dict):
            # Legacy positional 2-modal call: (ks_features, accel_features).
            feats: dict[str, np.ndarray] = {
                "keystroke": features, "accel": accel_features,
            }
        else:
            feats = features
        zero_list = [str(n) for n in (zero_modalities or ())]
        zero_set = set(zero_list)
        # Transmit only the present (non-zeroed) modalities.
        names = [n for n in feats if n not in zero_set]
        arrs = [np.ascontiguousarray(feats[n], dtype=np.float32) for n in names]
        header_extra: dict[str, Any] = {
            "modalities": names,
            "shapes": [list(a.shape) for a in arrs],
            "dtype": "float32",
        }
        if zero_list:
            header_extra["zero_modalities"] = zero_list
        blob = b"".join(a.tobytes() for a in arrs)
        header, ct_bytes = self._exchange(
            "fused_embed_and_encrypt", header_extra, blob,
        )
        if len(ct_bytes) != int(header["ct_len"]):
            raise RuntimeError(
                f"fused_embed_and_encrypt ct_bytes len {len(ct_bytes)} "
                f"!= header ct_len {header['ct_len']}"
            )
        return ct_bytes, header

    def provision_trivium_key(
        self, user_id: str, client_pubkey_der_b64: str,
    ) -> dict[str, Any]:
        """M3 Phase-C: ask the enclave to generate + seal a per-user Trivium key
        and return it ECIES-wrapped to the enrolling client.

        ``client_pubkey_der_b64`` is the client's ephemeral P-256 public key
        (DER, base64). The response carries the enclave's ephemeral public key,
        a GCM nonce, and the wrapped key (all base64); the untrusted host only
        relays ciphertext, never the key in clear.
        """
        header, _blob = self._exchange(
            "provision_trivium_key",
            header_extra={
                "user_id": user_id,
                "client_pubkey_der_b64": client_pubkey_der_b64,
            },
        )
        return header

    def trivium_recover_and_encrypt(
        self, trivium_ct: bytes, key_hex: str | None = None,
        iv_hex: str | None = None, *, user_id: str = "",
    ) -> tuple[bytes, dict[str, Any]]:
        """FR-3 Trivium-BTF: hand a Trivium ciphertext to the enclave, get back
        a CKKS ciphertext of the recovered embedding.

        Phase C (sealed): pass ``user_id`` (a provisioned user) + ``iv_hex``; the
        enclave uses the sealed per-user key and the host never sees a key.
        Legacy benchmark: pass ``key_hex`` + ``iv_hex`` for the per-request key.

        The enclave does classical Trivium decrypt (microseconds),
        dequantisation, and CKKS encrypt. Avoids the homomorphic Trivium
        evaluation that would otherwise dominate the cycle budget.
        """
        if iv_hex is None:
            raise ValueError("trivium_recover_and_encrypt requires iv_hex")
        header_extra: dict[str, Any] = {"trivium_iv_hex": iv_hex}
        if user_id:
            header_extra["user_id"] = user_id
        if key_hex is not None:
            header_extra["trivium_key_hex"] = key_hex
        header, ct_bytes = self._exchange(
            "trivium_recover_and_encrypt",
            header_extra=header_extra,
            blob=trivium_ct,
        )
        if len(ct_bytes) != int(header["ct_len"]):
            raise RuntimeError(
                f"trivium_recover_and_encrypt ct_bytes len {len(ct_bytes)} "
                f"!= header ct_len {header['ct_len']}"
            )
        return ct_bytes, header

    def decrypt_and_judge(
        self, ct_dist_bytes: bytes, nonce_hex: str | None = None,
        *, user_id: str = "",
    ) -> tuple[dict[str, Any], bytes]:
        """Decrypt + threshold compare inside the enclave.

        When ``nonce_hex`` is set (32-byte challenge as 64 hex chars),
        the worker also produces a FIDO2 ECDSA P-256 signature over
        (verdict || nonce || sha256(ct_dist_bytes)) and returns it as
        the response blob. Caller forwards (verdict, nonce, signature)
        to VM 2 ``/fido/verify`` for the RP-side check.
        """
        header_extra: dict[str, Any] = {}
        if nonce_hex:
            header_extra["nonce_hex"] = nonce_hex
        if user_id:
            header_extra["user_id"] = user_id  # S5: bind the assertion to user_id
        header, sig_bytes = self._exchange(
            "decrypt_and_judge", header_extra=header_extra or None, blob=ct_dist_bytes,
        )
        return header, sig_bytes

    def decrypt_and_judge_masked(
        self,
        ct_dist_bytes: bytes,
        ct_threshold_bytes: bytes,
        nonce_hex: str | None = None,
        *, user_id: str = "",
    ) -> tuple[dict[str, Any], bytes]:
        """Masked-domain compare inside the enclave.

        Passes both ciphertexts to the worker concatenated as a
        single blob; ``ct_dist_len`` in the header tells the worker
        where to split. The enclave decrypts both, compares masked
        Dist² < masked threshold, never sees the unmasked Dist² or
        the per-cycle r_n in plain. Optionally also signs the
        verdict with FIDO2 when nonce_hex is set.

        The returned header is verdict-only: it carries ``passed``
        (plus timings and, when signed, the FIDO fields) and does NOT
        return the decrypted masked scalars. Returning both masked
        values would let the host subtract them (r_n cancels) and
        recover the real Dist², so the worker withholds them to keep
        the distance-oracle defense real against a host-side observer.
        """
        header_extra: dict[str, Any] = {
            "ct_dist_len": len(ct_dist_bytes),
        }
        if nonce_hex:
            header_extra["nonce_hex"] = nonce_hex
        if user_id:
            header_extra["user_id"] = user_id  # S5: bind the assertion to user_id
        header, sig_bytes = self._exchange(
            "decrypt_and_judge_masked",
            header_extra=header_extra,
            blob=ct_dist_bytes + ct_threshold_bytes,
        )
        return header, sig_bytes

    # ----- Solution 2 (C1 fix): host-relayed multi-round secure comparison -----

    @contextmanager
    def compare_session(self) -> Iterator["EnclaveClient"]:
        """Hold the worker connection for one full multi-round comparison.

        The worker serves one client at a time, so the init/round* sequence must
        not interleave with other ops; this acquires ``self._lock`` once for the
        whole comparison. ``compare_init``/``compare_round`` below use the
        lock-free ``_exchange_locked`` and assume this lock is held. A
        mid-protocol connection drop discards the enclave's session state, so the
        caller must RESTART the comparison from init, never resume.
        """
        with self._lock:
            yield self

    def compare_init(
        self, ct_blinded_bytes: bytes, nonce_hex: str | None, session_id: int,
        *, user_id: str = "",
    ) -> tuple[bytes | None, bool, bool | None, bytes]:
        """Start the enclave half: hand it the blinded distance ciphertext; get
        back the first protocol message batch (opaque, relayed verbatim to VM 2).

        Returns ``(batch_blob, done, verdict, signature)``. On init ``done`` is
        False, ``batch_blob`` is the enclave's first batch, and verdict/signature
        are unset. Must be called inside ``compare_session``.
        """
        header_extra: dict[str, Any] = {"session_id": int(session_id)}
        if nonce_hex:
            header_extra["nonce_hex"] = nonce_hex
        if user_id:
            header_extra["user_id"] = user_id  # S5: bind the assertion to user_id
        header, blob = self._exchange_locked(
            "compare_init", header_extra=header_extra, blob=ct_blinded_bytes,
        )
        if bool(header.get("done")):
            return None, True, bool(header.get("passed")), blob
        return blob, False, None, b""

    def compare_round(
        self, session_id: int, batch_blob: bytes,
    ) -> tuple[bytes | None, bool, bool | None, bytes]:
        """Advance the enclave half with the server's relayed batch. Returns
        ``(batch_blob, done, verdict, signature)``: while running, ``batch_blob``
        is the enclave's next batch; once ``done``, ``verdict`` is the bit and
        ``signature`` is the FIDO assertion over (verdict ‖ nonce ‖
        sha256(ct_bound)). Must be called inside ``compare_session``.
        """
        header, blob = self._exchange_locked(
            "compare_round", header_extra={"session_id": int(session_id)}, blob=batch_blob,
        )
        if bool(header.get("done")):
            return None, True, bool(header.get("passed")), blob
        return blob, False, None, b""

    def get_compare_schemes(self) -> bytes:
        """Pull the enclave's PUBLIC Paillier/DGK schemes (no secret keys), once
        at startup, to forward to VM 2 so it can encrypt y before the relay."""
        header, blob = self._exchange("get_compare_schemes")
        if len(blob) != int(header.get("schemes_len", -1)):
            raise RuntimeError(
                f"get_compare_schemes blob len {len(blob)} != "
                f"header schemes_len {header.get('schemes_len')}"
            )
        return blob

    def get_fido_pubkey(self) -> bytes:
        """Pull the enclave's FIDO2 public key (DER SubjectPublicKeyInfo)."""
        header, pub_der = self._exchange("get_fido_pubkey")
        if len(pub_der) != int(header["pubkey_len"]):
            raise RuntimeError(
                f"fido pubkey blob len {len(pub_der)} != "
                f"header pubkey_len {header['pubkey_len']}"
            )
        return pub_der

    def get_quote(self, bind_value: bytes = b"") -> tuple[bytes, bytes, float]:
        """Pull a fresh DCAP quote from the enclave.

        ``bind_value`` is the value the quote's report_data commits to;
        when empty the enclave binds its FIDO public key (legacy badge /
        /fido/register-attested). VM 1 passes the serialized CKKS public
        key for attested /init.

        Returns ``(report_data, quote_bytes, quote_ms)``. ``report_data``
        is exactly 64 bytes: sha256(bound value) ‖ zero_pad[32]; the
        relying party re-derives it and checks the binding. The quote is
        the raw ECDSA-signed Intel SGX quote blob, ready to POST to
        Azure Attestation Service.
        """
        header, blob = self._exchange("get_quote", blob=bind_value)
        report_data_len = int(header["report_data_len"])
        quote_len = int(header["quote_len"])
        if len(blob) != report_data_len + quote_len:
            raise RuntimeError(
                f"get_quote blob len {len(blob)} != "
                f"report_data_len + quote_len ({report_data_len + quote_len})"
            )
        report_data = blob[:report_data_len]
        quote_bytes = blob[report_data_len:]
        return report_data, quote_bytes, float(header.get("quote_ms", 0.0))
