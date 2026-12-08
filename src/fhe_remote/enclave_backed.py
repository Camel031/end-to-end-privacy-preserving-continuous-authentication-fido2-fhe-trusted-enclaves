"""RemoteFHEServer variant that delegates CKKS crypto to the in-enclave worker.

Where the original `RemoteFHEServer` holds a `CKKSContext` (and
therefore the secret key) directly inside the uvicorn process, this
class holds an `EnclaveClient` instead. The CryptoContext + SK live
inside the Gramine-SGX worker on the same VM, and every encrypt /
decrypt round-trips through a Unix-domain socket.

Public surface mirrors `RemoteFHEServer` enough that the streaming
endpoint in `src/server/app.py` can swap between them at startup.
"""
from __future__ import annotations

import base64
import os
from typing import Any

import requests

from src.fhe.secure_compare_relay import run_secure_compare as _relay_secure_compare
from src.server.enclave_client import EnclaveClient

# Solution 2 (C1 fix) opt-in, same flag as src/server/app.py. When set, the
# mobile path runs the 2-party secure comparison (only the verdict bit leaks)
# instead of the masked-distance judge. Default off until validated on SGX.
_SECURE_COMPARE = os.environ.get("BBMAS_SECURE_COMPARE") == "1"


class _VM2CompareTransport:
    """Server (Initiator) transport for the host relay loop: each step POSTs the
    opaque message batch to VM 2's /compare/* and returns (batch_bytes, done)."""

    def __init__(self, remote_url: str, timeout_s: float) -> None:
        self.remote_url = remote_url
        self.timeout_s = timeout_s

    def _step(self, path: str, session_id: int, batch: bytes) -> tuple[bytes, bool]:
        batch_b64 = base64.b64encode(batch).decode() if batch else ""
        r = requests.post(
            f"{self.remote_url}{path}",
            json={"session_id": int(session_id), "batch_b64": batch_b64},
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        body = r.json()
        out = base64.b64decode(body["batch_b64"]) if body.get("batch_b64") else b""
        return out, bool(body.get("done"))

    def compare_init(self, session_id: int, batch: bytes) -> tuple[bytes, bool]:
        return self._step("/compare/init", session_id, batch)

    def compare_round(self, session_id: int, batch: bytes) -> tuple[bytes, bool]:
        return self._step("/compare/round", session_id, batch)


# VM 2 is untrusted. Before forwarding a
# returned ciphertext to the enclave for decryption, sanity-check its
# size against the live ciphertext we sent. The Dist² ciphertext is
# mod-switched down to a single RNS limb (see ckks_ops.compress_to), so
# in practice it lands around 0.25x the fresh live ct, while the masked
# threshold ct is a fresh full-size encryption (~1.0x). The [0.1, 3.0]
# envelope is deliberately generous: it rejects obvious garbage / DoS
# payloads (a few stray bytes, or an absurdly large blob) early with a
# clear error. It is NOT a content check -- a malformed blob of
# plausible size still reaches the enclave deserializer, which the
# worker already wraps in try/except and turns into a typed error rather
# than a crash. This is defense-in-depth on size, not authentication.
_CT_SIZE_MIN_RATIO = 0.1
_CT_SIZE_MAX_RATIO = 3.0

# FW-mobile: VM 2 keys its template + threshold registries by bare
# user_id, so a user enrolled on both the keystroke (128-d) and mobile
# (256-d fused) paths would have one template overwrite the other.
# Mobile templates therefore live under a prefixed remote id; the
# prefix never leaves the host orchestration layer (HTTP clients keep
# using the bare user_id).
MOBILE_REMOTE_PREFIX = "mobile::"

# Dual-template fallback: the passive/continuous (touch-absent) 3-modal template
# lives under a SECOND prefixed remote id so it never collides with the 4-modal
# ``mobile::`` template. VM 2 keys every registry (templates, thresholds, update
# counters) by the opaque id string, so a second id needs ZERO VM 2 change.
MOBILE3_REMOTE_PREFIX = "mobile3::"


def mobile_remote_id(user_id: str) -> str:
    return f"{MOBILE_REMOTE_PREFIX}{user_id}"


def mobile3_remote_id(user_id: str) -> str:
    return f"{MOBILE3_REMOTE_PREFIX}{user_id}"


def _mobile_base_id(remote_id: str) -> str | None:
    """Return the bare user_id if ``remote_id`` is a mobile/mobile3 remote id,
    else None. Used by delete_user to purge BOTH templates for a mobile user."""
    if remote_id.startswith(MOBILE3_REMOTE_PREFIX):
        return remote_id[len(MOBILE3_REMOTE_PREFIX):]
    if remote_id.startswith(MOBILE_REMOTE_PREFIX):
        return remote_id[len(MOBILE_REMOTE_PREFIX):]
    return None


class EnclaveBackedRemoteFHEServer:
    """Same role as RemoteFHEServer; CKKS keys held in SGX enclave worker."""

    def __init__(
        self,
        enclave_client: EnclaveClient,
        remote_url: str,
        *,
        timeout_s: float = 60.0,
        push_rotation_keys: bool = True,
        threshold_squared: float | None = None,
        embedding_dim: int = 128,
    ) -> None:
        self.enclave_client = enclave_client
        self.remote_url = remote_url.rstrip("/")
        self.timeout_s = timeout_s
        self.embedding_dim = int(embedding_dim)
        self.templates: dict[str, bool] = {}
        self.last_remote_compute_ms: float | None = None
        # Enclave persists keys (Gramine sealed files with the enclave
        # worker, keys_dir on disk without it), so the RP server is asked to preserve
        # any templates it already holds for this PK fingerprint.
        self.keys_persisted: bool = True
        # FIDO2 two-step signature (spec FR-6): cache the enclave's public key
        # once at construction so we can register it per user during
        # /enroll without re-querying the enclave each time.
        self._fido_pubkey_der: bytes = enclave_client.get_fido_pubkey()
        # Distance-oracle defense: when set, push to VM 2
        # at /init so VM 2 can mask Dist² + τ per cycle. None disables.
        self._threshold_squared = threshold_squared
        self.noise_injection_enabled: bool = False
        self._push_init(push_rotation_keys=push_rotation_keys)
        self._sync_templates_from_remote()

    # ----- /init: pull bundle from enclave, push to RP server -----

    def _push_init(self, *, push_rotation_keys: bool) -> None:
        bundle = self.enclave_client.get_public_bundle()
        payload: dict[str, Any] = {
            "cc_b64": base64.b64encode(bundle["cc"]).decode(),
            "pk_b64": base64.b64encode(bundle["pk"]).decode(),
            "eval_mult_b64": base64.b64encode(bundle["mult"]).decode(),
            "preserve_templates": True,
            "embedding_dim": self.embedding_dim,
        }
        if push_rotation_keys:
            payload["eval_rot_b64"] = base64.b64encode(bundle["rot"]).decode()
        if self._threshold_squared is not None:
            payload["threshold_squared"] = float(self._threshold_squared)
        # bind /init to enclave attestation -- fetch a
        # DCAP quote whose report_data commits to the CKKS public key VM 2
        # is about to trust, so a MITM cannot inject its own key. Best
        # effort: a non-SGX host can't produce a quote, so /init stays
        # unattested there (VM 2 only requires the quote when an MRENCLAVE
        # pin is configured).
        try:
            _, quote_bytes, _ = self.enclave_client.get_quote(bind_value=bundle["pk"])
            payload["quote_b64"] = base64.b64encode(quote_bytes).decode()
        except Exception:  # noqa: BLE001
            pass
        r = requests.post(
            f"{self.remote_url}/init", json=payload, timeout=self.timeout_s,
        )
        r.raise_for_status()
        body = r.json()
        self.noise_injection_enabled = bool(body.get("noise_injection_enabled", False))
        self._push_compare_schemes()

    def _push_compare_schemes(self) -> None:
        """Solution 2: pull the enclave's PUBLIC Paillier/DGK schemes once and
        push them to VM 2, so the server can encrypt y before the per-cycle
        relay. Best-effort: a legacy worker without secure_compare support leaves
        VM 2 unprovisioned and the masked path keeps working."""
        try:
            schemes_bytes = self.enclave_client.get_compare_schemes()
        except Exception:  # noqa: BLE001 - legacy worker / no SGX
            return
        try:
            r = requests.post(
                f"{self.remote_url}/compare/schemes",
                json={"schemes_b64": base64.b64encode(schemes_bytes).decode()},
                timeout=self.timeout_s,
            )
            r.raise_for_status()
        except requests.RequestException:
            pass

    def _sync_templates_from_remote(self) -> None:
        """Pull the enrolled user list from RP server into ``self.templates``."""
        try:
            r = requests.get(
                f"{self.remote_url}/users", timeout=self.timeout_s,
            )
            r.raise_for_status()
            for user_id in r.json().get("users", []):
                self.templates[user_id] = True
        except requests.RequestException:
            pass

    # ----- bytes-in / bytes-out methods (no CryptoContext in this process) -----

    def push_template_bytes(self, user_id: str, ct_bytes: bytes) -> int:
        """Push a pre-encrypted template (bytes from enclave) to RP server.

        Also registers the enclave's FIDO2 public key under this
        ``user_id`` so subsequent /authenticate calls can verify the
        two-step signature (spec FR-6). Uses the attested registration
        path (/fido/register-attested) when a fresh DCAP quote is
        available, falling back to the plain /fido/register path
        otherwise. The attested path binds the FIDO pubkey to the
        enclave's MRENCLAVE via the quote's report_data field, which
        the RP server validates before accepting the pubkey.
        """
        ct_b64 = base64.b64encode(ct_bytes).decode()
        r = requests.post(
            f"{self.remote_url}/enroll",
            json={"user_id": user_id, "ct_b64": ct_b64},
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        self.templates[user_id] = True

        # Register the (shared) enclave FIDO pubkey for this user. All
        # enrolled users share the same pubkey because there's one
        # enclave-bound credential per VM; the per-user mapping just
        # makes /fido/verify simpler to call.
        pub_b64 = base64.b64encode(self._fido_pubkey_der).decode()

        attested_ok = False
        try:
            # FR-6 Step 1: pull a fresh DCAP quote whose report_data
            # binds the FIDO pubkey, and submit it together with the
            # pubkey to /fido/register-attested. The RP server will
            # verify the binding + MRENCLAVE pin before accepting.
            _, quote_bytes, _ = self.enclave_client.get_quote()
            quote_b64 = base64.b64encode(quote_bytes).decode()
            r_attest = requests.post(
                f"{self.remote_url}/fido/register-attested",
                json={
                    "user_id": user_id,
                    "pubkey_der_b64": pub_b64,
                    "quote_b64": quote_b64,
                },
                timeout=self.timeout_s,
            )
            r_attest.raise_for_status()
            attested_ok = True
        except Exception:  # noqa: BLE001
            # Attested path may fail because (a) the enclave can't
            # produce a quote (AESM not running / no SGX), (b) the
            # MRENCLAVE doesn't match VM 2's pin, or (c) the quote
            # is corrupted. We fall through to the legacy register
            # path so enrollment still works in dev / smoke
            # environments; production deployments should set
            # BBMAS_PINNED_MRENCLAVE_HEX on VM 2 to force attested
            # registration to succeed (or fail enrollment loudly).
            pass

        if not attested_ok:
            try:
                r2 = requests.post(
                    f"{self.remote_url}/fido/register",
                    json={"user_id": user_id, "pubkey_der_b64": pub_b64},
                    timeout=self.timeout_s,
                )
                r2.raise_for_status()
            except requests.RequestException:
                # FIDO registration failure shouldn't block enrollment
                # of the ciphertext template; /authenticate will
                # surface the missing pubkey explicitly when
                # /fido/verify 404s.
                pass

        return len(ct_bytes)

    def compute_distance_bytes(
        self, user_id: str, ct_live_bytes: bytes, *, unmask: bool = False,
    ) -> tuple[bytes, bytes | None]:
        """Send pre-encrypted live ct to RP server; return (ct_dist, ct_threshold_or_none).

        When VM 2 has noise injection enabled, it returns
        a second ciphertext encrypting (τ + r_n) alongside the masked
        Dist² + r_n. Caller forwards both to the enclave so the
        threshold compare happens in the masked domain — the enclave
        never sees the actual Dist² or r_n. When noise is disabled
        the second ciphertext is None and the legacy single-ct
        decrypt path is used.
        """
        if user_id not in self.templates:
            raise KeyError(f"User {user_id!r} is not enrolled")
        ct_b64 = base64.b64encode(ct_live_bytes).decode()
        body: dict[str, Any] = {"user_id": user_id, "ct_b64": ct_b64}
        if unmask:
            body["unmask"] = True
        r = requests.post(
            f"{self.remote_url}/distance", json=body, timeout=self.timeout_s,
        )
        r.raise_for_status()
        body = r.json()
        ct_dist_bytes = base64.b64decode(body["ct_b64"])
        compute_ms = body.get("compute_ms")
        self.last_remote_compute_ms = (
            float(compute_ms) if compute_ms is not None else None
        )
        ct_threshold_b64 = body.get("ct_threshold_b64")
        ct_threshold_bytes = (
            base64.b64decode(ct_threshold_b64) if ct_threshold_b64 else None
        )

        sent = len(ct_live_bytes)
        self._check_ct_size(ct_dist_bytes, sent, "dist")
        if ct_threshold_bytes is not None:
            self._check_ct_size(ct_threshold_bytes, sent, "threshold")
        return ct_dist_bytes, ct_threshold_bytes

    def run_secure_compare(
        self, user_id: str, ct_live_bytes: bytes, nonce_hex: str | None,
    ) -> tuple[bool, bytes, bytes]:
        """Solution 2 (C1 fix): the verdict path that replaces
        compute_distance_bytes + decrypt_and_judge_masked.

        1. VM 2 computes Enc(Dist^2) and blinds it in the encrypted domain
           (/distance/blind), returning the single blinded ciphertext + a
           session_id keyed to the per-cycle mask r.
        2. The host relays a multi-round 2-party comparison between the enclave
           (KeyHolder, holds the secret keys, decrypts ONLY the blinded share)
           and VM 2 (Initiator, holds tau and r). Only the verdict bit is learned.
        3. The enclave signs (verdict || nonce || sha256(ct_blinded)) with FIDO.

        Returns ``(verdict, signature, ct_bound_bytes)`` where ct_bound_bytes is
        the blinded ciphertext the signature commits to (forward to VM 2
        /fido/verify together with verdict + nonce).
        """
        if user_id not in self.templates:
            raise KeyError(f"User {user_id!r} is not enrolled")

        # 1. blinded distance
        import time as _time
        _t0 = _time.perf_counter()
        ct_b64 = base64.b64encode(ct_live_bytes).decode()
        r = requests.post(
            f"{self.remote_url}/distance/blind",
            json={"user_id": user_id, "ct_b64": ct_b64},
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        body = r.json()
        ct_blinded_bytes = base64.b64decode(body["ct_b64"])
        session_id = int(body["session_id"])
        compute_ms = body.get("compute_ms")
        self.last_remote_compute_ms = (
            float(compute_ms) if compute_ms is not None else None
        )
        self._check_ct_size(ct_blinded_bytes, len(ct_live_bytes), "blind")
        # Host wall-clock split (review #36): the blinded-distance round-trip
        # (step 1) vs the multi-round two-party comparison relay (step 2+3), so
        # the latency table can report the relay as its own stage.
        _t_blind = _time.perf_counter()
        self.last_distance_ms = (_t_blind - _t0) * 1000.0

        # 2.+3. relay the comparison; hold the enclave connection for the whole
        # exchange (single-connection worker) and restart-on-drop is the caller's
        # job since a dropped connection loses the enclave session state.
        server = _VM2CompareTransport(self.remote_url, self.timeout_s)
        with self.enclave_client.compare_session() as enclave:
            verdict, signature = _relay_secure_compare(
                ct_blinded_bytes, nonce_hex, session_id,
                enclave=enclave, server=server, user_id=user_id,
            )
        self.last_secure_compare_ms = (_time.perf_counter() - _t_blind) * 1000.0
        return bool(verdict), signature or b"", ct_blinded_bytes

    @staticmethod
    def _check_ct_size(ct_bytes: bytes, sent_bytes: int, label: str) -> None:
        """Reject a returned ciphertext whose size is implausible.

        The enclave deserializes whatever VM 2 returns; a malformed blob
        could crash the parser. Bounding the size against the sent live
        ciphertext turns that into an explicit, early rejection.
        """
        low = int(_CT_SIZE_MIN_RATIO * sent_bytes)
        high = int(_CT_SIZE_MAX_RATIO * sent_bytes)
        n = len(ct_bytes)
        if n < low or n > high:
            raise ValueError(
                f"implausible {label} ciphertext from VM 2: {n} bytes "
                f"outside expected [{low}, {high}] for a {sent_bytes}-byte "
                f"live ciphertext"
            )

    def fido_verify(
        self,
        user_id: str,
        nonce_hex: str,
        passed: bool,
        signature_bytes: bytes,
        ct_dist_bytes: bytes,
    ) -> dict[str, Any]:
        """Ask the RP server to verify the enclave's assertion signature.

        Caller hands in the (verdict, nonce, signature) tuple from the
        enclave + the ct_dist bytes the signature was computed against.
        VM 2 recomputes the message hash and ECDSA-verifies under the
        registered public key. Returns the JSON response — call site
        decides what to do with ``accepted: false`` (typically: surface
        as auth failure even if the FHE distance² was below threshold).
        """
        r = requests.post(
            f"{self.remote_url}/fido/verify",
            json={
                "user_id": user_id,
                "nonce_hex": nonce_hex,
                "passed": passed,
                "signature_b64": base64.b64encode(signature_bytes).decode(),
                "ct_dist_b64": base64.b64encode(ct_dist_bytes).decode(),
            },
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        return r.json()

    def update_template_bytes(
        self, user_id: str, ct_live_bytes: bytes, alpha: float | None = None,
    ) -> dict[str, Any]:
        """Trigger an FHE-domain EMA template update on VM 2 (spec FR-9).

        ``ct_template' = α * ct_template + (1 - α) * ct_live``

        Caller invokes this only after a verdict-pass cycle -- we
        never want to integrate behaviour from a failed authenticate
        into the user's template. Returns the VM 2 JSON body so the
        caller can log timings / sizes.
        """
        if user_id not in self.templates:
            raise KeyError(f"User {user_id!r} is not enrolled")
        body: dict[str, Any] = {
            "user_id": user_id,
            "ct_live_b64": base64.b64encode(ct_live_bytes).decode(),
        }
        if alpha is not None:
            body["alpha"] = float(alpha)
        r = requests.post(
            f"{self.remote_url}/template/update",
            json=body,
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        return r.json()

    # ----- FW-mobile: four-modal (keystroke + accel) fused path -----
    #
    # Same trust boundaries as the keystroke flow: the fused embed +
    # CKKS encrypt happen inside the enclave worker, VM 2 only ever
    # sees ciphertext, and the verdict comes out of the enclave's
    # masked-domain compare. The HTTP layer (src/server/app.py) owns
    # nonce validation, FIDO verify, trust EMA, and response shaping.

    def is_mobile_enrolled(self, user_id: str) -> bool:
        return mobile_remote_id(user_id) in self.templates

    def is_mobile3_enrolled(self, user_id: str) -> bool:
        """True when the touch-zeroed 3-modal fallback template exists (a user
        enrolled after the dual-template change; legacy users have only mobile::)."""
        return mobile3_remote_id(user_id) in self.templates

    def enroll_mobile(
        self,
        user_id: str,
        features: Any,
        accel_features: Any = None,
        *,
        threshold_squared: float,
        threshold_squared_3: float | None = None,
        zero_modalities_3: tuple[str, ...] | list[str] = ("touch",),
    ) -> dict[str, Any]:
        """Enrol the fused N-modal mobile template(s) through the enclave.

        ``features`` is either an ordered ``{modality: features}`` mapping
        (N-modal) or, for the legacy 2-modal call, the keystroke array with
        ``accel_features`` as the second array. Pipeline: in-enclave fused
        embed + encrypt -> push ciphertext to VM 2 under the prefixed remote id
        (also registers the enclave FIDO pubkey for that id) -> pin the mobile
        operating point as a per-user threshold² override on VM 2 so the masked
        compare uses the mobile τ, not the keystroke default.

        Dual template (passive/continuous fallback): when ``threshold_squared_3``
        is provided, a SECOND touch-zeroed template is built from the SAME enrol
        features (the ``zero_modalities_3`` block replaced by zeros, renormalised)
        and stored under the ``mobile3::`` remote id with its own threshold. This
        is the 3-modal operating point used when a verify probe carries no touch.
        Enrol still requires the full modality set (the caller builds both
        templates from one enrolment). ``threshold_squared_3=None`` keeps the
        legacy single-template behaviour (2-modal path / no touch modality).
        """
        ct_bytes, timings = self.enclave_client.fused_embed_and_encrypt(
            features, accel_features,
        )
        remote_id = mobile_remote_id(user_id)
        self.push_template_bytes(remote_id, ct_bytes)
        self.set_user_threshold(remote_id, threshold_squared)
        result: dict[str, Any] = {
            "remote_user_id": remote_id,
            "ct_bytes": len(ct_bytes),
            "timings": timings,
        }
        if threshold_squared_3 is not None:
            ct3_bytes, timings3 = self.enclave_client.fused_embed_and_encrypt(
                features, accel_features, zero_modalities=list(zero_modalities_3),
            )
            remote_id_3 = mobile3_remote_id(user_id)
            self.push_template_bytes(remote_id_3, ct3_bytes)
            self.set_user_threshold(remote_id_3, threshold_squared_3)
            result["remote_user_id_3"] = remote_id_3
            result["ct_bytes_3"] = len(ct3_bytes)
            result["timings_3"] = timings3
        return result

    def authenticate_mobile(
        self,
        user_id: str,
        features: Any,
        accel_features: Any = None,
        nonce_hex: str | None = None,
        *,
        touch_present: bool = True,
        zero_modalities_3: tuple[str, ...] | list[str] = ("touch",),
    ) -> dict[str, Any]:
        """One mobile authenticate cycle through enclave + VM 2.

        ``features`` is either an ordered ``{modality: features}`` mapping
        (N-modal) or, for the legacy 2-modal call, the keystroke array with
        ``accel_features`` as the second array. Returns the enclave verdict
        header plus the artefacts the HTTP layer needs downstream (signature
        for /fido/verify, ct_live for the FR-9 template update, ct_dist for the
        signature binding).

        Routing by touch presence: ``touch_present=True`` (default) compares the
        4-modal probe against the ``mobile::`` template + τ₄. ``touch_present=
        False`` builds a touch-zeroed 3-modal probe (``zero_modalities_3`` block
        zeroed on the probe, matching the stored ``mobile3::`` template) and
        compares against the ``mobile3::`` template + τ₃. The returned
        ``remote_user_id`` is the SELECTED id, so FR-9 template update + FIDO
        verify downstream bind to the template actually used this cycle.
        """
        if touch_present:
            remote_id = mobile_remote_id(user_id)
            zero_mods: list[str] = []
        else:
            remote_id = mobile3_remote_id(user_id)
            zero_mods = list(zero_modalities_3)
        if remote_id not in self.templates:
            raise KeyError(
                f"User {user_id!r} is not enrolled on the mobile path "
                f"(remote id {remote_id!r})"
            )
        # Only pass zero_modalities on the 3-modal branch so the 4-modal / legacy
        # 2-modal call signature is byte-identical to before (back-compat).
        if zero_mods:
            ct_live_bytes, timings = self.enclave_client.fused_embed_and_encrypt(
                features, accel_features, zero_modalities=zero_mods,
            )
        else:
            ct_live_bytes, timings = self.enclave_client.fused_embed_and_encrypt(
                features, accel_features,
            )
        if _SECURE_COMPARE:
            # Solution 2 (C1 fix) on the mobile path: blinded distance + 2-party
            # secure comparison against the per-user mobile τ (set on the
            # mobile:: remote id at enrolment), only the verdict bit leaks. The
            # FIDO signature binds to the blinded ciphertext.
            passed, signature, ct_bound = self.run_secure_compare(
                remote_id, ct_live_bytes, nonce_hex,
            )
            return {
                "verdict": {"passed": passed},
                "signature": signature,
                "ct_dist_bytes": ct_bound,
                "ct_live_bytes": ct_live_bytes,
                "remote_user_id": remote_id,
                "timings": timings,
            }
        ct_dist_bytes, ct_threshold_bytes = self.compute_distance_bytes(
            remote_id, ct_live_bytes,
        )
        if ct_threshold_bytes is None:
            # Without the masked threshold ct the enclave would fall
            # back to its internal keystroke τ, silently judging the
            # mobile path at the wrong operating point. Refuse loudly.
            raise RuntimeError(
                "mobile authenticate requires VM 2 noise injection: "
                "/distance returned no masked threshold ciphertext"
            )
        verdict, signature = self.enclave_client.decrypt_and_judge_masked(
            ct_dist_bytes, ct_threshold_bytes, nonce_hex=nonce_hex,
        )
        return {
            "verdict": verdict,
            "signature": signature,
            "ct_dist_bytes": ct_dist_bytes,
            "ct_live_bytes": ct_live_bytes,
            "remote_user_id": remote_id,
            "timings": timings,
        }

    def set_user_threshold(self, user_id: str, threshold_squared: float) -> None:
        """Push a per-user τ² override to VM 2 (spec FR-9 dynamic τ)."""
        r = requests.post(
            f"{self.remote_url}/thresholds/{user_id}",
            json={"threshold_squared": float(threshold_squared)},
            timeout=self.timeout_s,
        )
        r.raise_for_status()

    def _delete_remote_template(self, remote_id: str) -> None:
        r = requests.delete(
            f"{self.remote_url}/templates/{remote_id}", timeout=self.timeout_s,
        )
        if r.status_code not in (204, 404):
            r.raise_for_status()
        self.templates.pop(remote_id, None)

    def _delete_remote_threshold(self, remote_id: str) -> None:
        """Best-effort removal of a per-user τ² override on VM 2 (tolerates 404
        and transport errors so cleanup never blocks user deletion)."""
        try:
            r = requests.delete(
                f"{self.remote_url}/thresholds/{remote_id}", timeout=self.timeout_s,
            )
            if r.status_code not in (204, 404):
                r.raise_for_status()
        except requests.RequestException:
            pass

    def delete_mobile(self, user_id: str) -> None:
        """Purge BOTH the 4-modal (mobile::) and 3-modal (mobile3::) templates +
        their per-user thresholds so no orphan 3-modal template or stale
        threshold is left on VM 2."""
        for rid in (mobile_remote_id(user_id), mobile3_remote_id(user_id)):
            self._delete_remote_template(rid)
            self._delete_remote_threshold(rid)

    def delete_user(self, user_id: str) -> None:
        # A mobile remote id deletes BOTH the 4-modal and 3-modal templates (+
        # their thresholds); a plain keystroke id deletes just that template
        # (unchanged behaviour).
        base = _mobile_base_id(user_id)
        if base is not None:
            self.delete_mobile(base)
        else:
            self._delete_remote_template(user_id)

    def reset(self) -> None:
        requests.post(f"{self.remote_url}/reset", timeout=self.timeout_s)
        self.templates.clear()

    def health(self) -> dict[str, Any]:
        r = requests.get(f"{self.remote_url}/health", timeout=self.timeout_s)
        r.raise_for_status()
        return r.json()
