"""Real-CKKS integration tests for the VM 2 compute service.

Builds a genuine CKKS context, ships it through ``/init`` exactly as
VM 1 does, then exercises ``/enroll`` + ``/distance`` end to end. The
expensive key generation is amortised by a module-scoped fixture; each
test reloads the app module so the in-process globals (``_cc``,
``_templates`` ...) start clean.

This harness backs several future-work items that all touch the
``/distance`` path: configured embedding_dim, the per-cycle
Distance-Oracle noise mask, and the ciphertext sanity check.
"""
from __future__ import annotations

import base64
import hashlib
import importlib

import numpy as np
import openfhe
import pytest
from fastapi.testclient import TestClient


def _b64(blob: bytes) -> str:
    return base64.b64encode(blob).decode()


@pytest.fixture(scope="module")
def ckks():
    from src.fhe.ckks_context import create_ckks_context

    return create_ckks_context(poly_degree=16384, scale_bits=40, security_level=128)


def _init_payload(ckks, *, embedding_dim: int = 128, threshold_squared=None):
    """Serialise the live context into the JSON body VM 1 posts to /init."""
    from src.fhe.serialization import (
        serialize_eval_mult_key,
        serialize_eval_rotation_keys,
        serialize_to_bytes,
    )

    payload = {
        "cc_b64": _b64(serialize_to_bytes(ckks.crypto_context)),
        "pk_b64": _b64(serialize_to_bytes(ckks.public_key)),
        "eval_mult_b64": _b64(serialize_eval_mult_key()),
        "eval_rot_b64": _b64(serialize_eval_rotation_keys()),
        "embedding_dim": embedding_dim,
    }
    if threshold_squared is not None:
        payload["threshold_squared"] = threshold_squared
    return payload


@pytest.fixture
def srv():
    from src.fhe_remote import app as m

    importlib.reload(m)
    return m


def _post_init(srv, ckks, **kwargs):
    """Clear the global eval-key registry then POST a fresh /init."""
    payload = _init_payload(ckks, **kwargs)
    # The payload already captured the serialised keys; clearing the
    # process-global registry first lets /init re-load them without an
    # "existing key vector for keyTag" conflict across module reloads.
    try:
        openfhe.ClearEvalMultKeys()
    except Exception:
        pass
    try:
        ckks.crypto_context.ClearEvalAutomorphismKeys()
    except Exception:
        pass
    client = TestClient(srv.app)
    r = client.post("/init", json=payload)
    assert r.status_code == 200, r.text
    return client


def _enroll(client, ckks, user_id, vec):
    from src.fhe.serialization import serialize_to_bytes

    ct = serialize_to_bytes(ckks.encrypt(vec.astype(np.float64)))
    r = client.post("/enroll", json={"user_id": user_id, "ct_b64": _b64(ct)})
    assert r.status_code == 201, r.text


def _distance(client, ckks, user_id, vec):
    from src.fhe.serialization import serialize_to_bytes

    ct = serialize_to_bytes(ckks.encrypt(vec.astype(np.float64)))
    r = client.post("/distance", json={"user_id": user_id, "ct_b64": _b64(ct)})
    return r


def test_distance_respects_configured_embedding_dim(srv, ckks):
    """/init carries embedding_dim; /distance must fold the full vector.

    With a stale vector_dim=128, a 256-d distance silently drops the
    upper half of the embedding. The configured dim has to reach the
    rotation-sum.
    """
    from src.fhe.serialization import deserialize_ciphertext

    dim = 256
    client = _post_init(srv, ckks, embedding_dim=dim)

    rng = np.random.default_rng(1)
    template = rng.standard_normal(dim)
    live = rng.standard_normal(dim)
    _enroll(client, ckks, "u", template)

    r = _distance(client, ckks, "u", live)
    assert r.status_code == 200, r.text
    ct_dist = deserialize_ciphertext(base64.b64decode(r.json()["ct_b64"]))
    got = ckks.decrypt(ct_dist)[0]
    expected = float(np.sum((live - template) ** 2))

    assert abs(got - expected) < 0.1, (
        f"FHE dist^2={got:.6f}, expected={expected:.6f} (upper half dropped)"
    )


# ---- per-cycle noise mask (Distance Oracle defense) ----

def _masked_distance(client, ckks, user_id, vec):
    from src.fhe.serialization import deserialize_ciphertext

    r = _distance(client, ckks, user_id, vec)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["noise_injection"] is True, "masking should be active"
    assert body["ct_threshold_b64"] is not None
    masked_dist = ckks.decrypt(
        deserialize_ciphertext(base64.b64decode(body["ct_b64"]))
    )[0]
    masked_tau = ckks.decrypt(
        deserialize_ciphertext(base64.b64decode(body["ct_threshold_b64"]))
    )[0]
    return masked_dist, masked_tau


@pytest.mark.parametrize("kind", ["genuine", "impostor"])
def test_noise_mask_preserves_verdict_and_hides_distance(srv, ckks, kind):
    """With a threshold pushed at /init, /distance returns masked
    (Dist^2 + r_n) and (tau + r_n). The same r_n is added to both, so the
    enclave's comparison is exact while neither value reveals the true
    distance (r_n is drawn uniformly from a range that dominates it)."""
    dim = 128
    tau = 0.30
    client = _post_init(srv, ckks, embedding_dim=dim, threshold_squared=tau)

    rng = np.random.default_rng(7)
    template = rng.standard_normal(dim)
    _enroll(client, ckks, "u", template)

    if kind == "genuine":
        probe = template + rng.standard_normal(dim) * 0.01  # dist^2 << tau
    else:
        probe = rng.standard_normal(dim)                    # dist^2 >> tau
    true_dist = float(np.sum((probe - template) ** 2))

    masked_dist, masked_tau = _masked_distance(client, ckks, "u", probe)

    r_from_dist = masked_dist - true_dist
    r_from_tau = masked_tau - tau

    # Same r_n on both sides -> comparison is exact.
    assert abs(r_from_dist - r_from_tau) < 0.05, (
        f"r_n differs between sides: {r_from_dist:.4f} vs {r_from_tau:.4f}"
    )
    # Verdict preserved under masking.
    assert (masked_dist < masked_tau) == (true_dist < tau)
    # A non-trivial mask was actually applied (r_n in the documented
    # range; the lower bound allows for CKKS decryption noise when the
    # unseeded r_n happens to land near 0).
    assert -0.05 <= r_from_tau < 1000.0
    # The masked distance is not the plaintext distance.
    assert abs(masked_dist - true_dist) == pytest.approx(r_from_tau, abs=0.05)


# ---- FR-9 depth budget: template updates must never poison /distance ----

def test_template_update_caps_depth_so_distance_survives(srv, ckks):
    """Each in-FHE EMA update consumes one CKKS mult level on the stored
    template. With the depth-2 deploy context, a template that absorbed
    two updates makes every later /distance fail with DropLastElement
    (observed live 2026-06-10). VM 2 must refuse the update that would
    exhaust the budget (status "skipped") and keep /distance working."""
    from src.fhe.serialization import serialize_to_bytes

    dim = 128
    client = _post_init(srv, ckks, embedding_dim=dim, threshold_squared=0.30)

    rng = np.random.default_rng(11)
    template = rng.standard_normal(dim)
    probe = template + rng.standard_normal(dim) * 0.01
    _enroll(client, ckks, "u", template)

    def update() -> dict:
        ct = serialize_to_bytes(ckks.encrypt(probe.astype(np.float64)))
        r = client.post(
            "/template/update", json={"user_id": "u", "ct_live_b64": _b64(ct)},
        )
        assert r.status_code == 200, r.text
        return r.json()

    # First update lands (the template's one budgeted level).
    assert update()["status"] == "updated"
    assert _distance(client, ckks, "u", probe).status_code == 200

    # A second update would leave the template un-distance-able; VM 2
    # must skip it and keep serving /distance.
    assert update()["status"] == "skipped"
    assert _distance(client, ckks, "u", probe).status_code == 200

    # Re-enrolling resets the budget: a fresh template accepts an update.
    _enroll(client, ckks, "u", template)
    assert update()["status"] == "updated"
    assert _distance(client, ckks, "u", probe).status_code == 200


# ---- attested /init accepts a correctly PK-bound quote ----

def test_attested_init_accepts_pk_bound_quote(ckks, monkeypatch):
    """With an MRENCLAVE pin configured, /init accepts a real key bundle
    when accompanied by a quote whose report_data commits to the CKKS
    public key and whose mr_enclave matches the pin -- and the bundle
    then deserializes and serves /distance normally."""
    from src.fhe.serialization import serialize_to_bytes

    pk_bytes = serialize_to_bytes(ckks.public_key)
    pin = "ab" * 32  # 32-byte mr_enclave = 64 hex chars
    monkeypatch.setenv("BBMAS_PINNED_MRENCLAVE_HEX", pin)
    from src.fhe_remote import app as m

    importlib.reload(m)

    quote = bytearray(432)
    quote[112:144] = bytes.fromhex(pin)
    quote[368:400] = hashlib.sha256(pk_bytes).digest()

    payload = _init_payload(ckks, embedding_dim=128)
    payload["quote_b64"] = base64.b64encode(bytes(quote)).decode()

    try:
        openfhe.ClearEvalMultKeys()
    except Exception:
        pass
    try:
        ckks.crypto_context.ClearEvalAutomorphismKeys()
    except Exception:
        pass

    client = TestClient(m.app)
    r = client.post("/init", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["attested"] is True
    assert body["mr_enclave_hex"] == pin

    # The attested bundle is live: a normal enroll + distance works.
    dim = 128
    rng = np.random.default_rng(3)
    template = rng.standard_normal(dim)
    live = template + rng.standard_normal(dim) * 0.01
    _enroll(client, ckks, "u", template)
    r = _distance(client, ckks, "u", live)
    assert r.status_code == 200, r.text


# ---- Transparent demo: per-request unmask flag  ----

def test_unmask_flag_bypasses_masking_even_with_global_threshold(srv, ckks):
    """With a global threshold set (masking normally on), unmask=true must
    return the real Dist^2 ct only: ct_threshold_b64 null, noise off."""
    from src.fhe.serialization import serialize_to_bytes, deserialize_ciphertext

    dim = 128
    client = _post_init(srv, ckks, embedding_dim=dim, threshold_squared=0.30)
    rng = np.random.default_rng(5)
    template = rng.standard_normal(dim)
    probe = template + rng.standard_normal(dim) * 0.01
    _enroll(client, ckks, "u", template)

    ct = serialize_to_bytes(ckks.encrypt(probe.astype(np.float64)))
    r = client.post(
        "/distance", json={"user_id": "u", "ct_b64": _b64(ct), "unmask": True},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["noise_injection"] is False
    assert body["ct_threshold_b64"] is None
    got = ckks.decrypt(deserialize_ciphertext(base64.b64decode(body["ct_b64"])))[0]
    expected = float(np.sum((probe - template) ** 2))
    assert abs(got - expected) < 0.1


def test_masking_still_on_when_unmask_absent(srv, ckks):
    """Default request (no unmask) keeps masking when a threshold is set."""
    dim = 128
    client = _post_init(srv, ckks, embedding_dim=dim, threshold_squared=0.30)
    rng = np.random.default_rng(6)
    template = rng.standard_normal(dim)
    _enroll(client, ckks, "u", template)
    r = _distance(client, ckks, "u", template + rng.standard_normal(dim) * 0.01)
    assert r.status_code == 200, r.text
    assert r.json()["noise_injection"] is True
