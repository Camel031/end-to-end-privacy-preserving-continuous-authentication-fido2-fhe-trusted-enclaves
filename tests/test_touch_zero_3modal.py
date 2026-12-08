"""Dual-template touch-zeroed 3-modal fallback verification (all CPU, no SGX).

Covers the passive/continuous auth fallback added on top of the Step-4 four-modal
enclave path:

 (a) the touch-zeroed 3-modal ENCRYPTED squared distance equals the plaintext
     squared L2 of the two touch-zeroed 512-d vectors (exact to CKKS tolerance),
     and equals the 384-d drop_touch distance (the operating-point equivalence);
 (b) a dual-template enrol/verify round-trip routes WITH touch -> mobile:: (τ₄)
     and WITHOUT touch -> mobile3:: (τ₃), with the FR-9 update + FIDO verify
     bound to the SELECTED template; plus a host-engine dual-template round-trip
     showing symmetric zeroing is required.

The pure-CKKS identity test (a1) and the mocked-VM2 routing test (b1) always
run. The engine/wire/host tests (a2, a3, b2) need the HMOG artifacts and skip on
a fresh clone.
"""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

_HMOG_CFG = Path("configs/deploy_hmog.yaml")
_MODS = ("keystroke", "touch", "accel", "gyro")
# drop_touch VAL operating point (docs/eval/hmog_4modal_eer_val.json), squared.
_TAU4 = 0.3078023570731869
_TAU3 = 0.32483028347139525


def _have_hmog() -> bool:
    if not _HMOG_CFG.is_file():
        return False
    for m in _MODS:
        run = Path(f"models/hmog_{m}_s0")
        if not all(
            (run / f).is_file() for f in ("encoder.onnx", "best_model.pt", "scaler.pkl")
        ):
            return False
    return True


def _mobile_cfg() -> dict:
    return yaml.safe_load(_HMOG_CFG.read_text())["enclave"]["mobile"]


def _synthetic_feats(seed: int) -> dict[str, np.ndarray]:
    """Schema-valid raw features for the four HMOG modalities (see
    tests/test_enclave_4modal_wire.py::_synthetic_feats)."""
    rng = np.random.default_rng(seed)
    ks = rng.random((200, 5)).astype(np.float32)
    ks[:, 4] = rng.integers(0, 128, size=200).astype(np.float32)
    touch = rng.random((200, 6)).astype(np.float32)
    touch[:, 5] = rng.integers(0, 4, size=200).astype(np.float32)
    accel = rng.random((400, 4)).astype(np.float32)
    gyro = rng.random((400, 4)).astype(np.float32)
    return {"keystroke": ks, "touch": touch, "accel": accel, "gyro": gyro}


# --------------------------------------------------------------------------
# (a1) Pure-CKKS identity on synthetic 512-d touch-zeroed vectors (always runs).
# --------------------------------------------------------------------------

def test_touch_zeroed_512d_ckks_distance_equals_plaintext_and_drop_touch() -> None:
    from src.fhe.fhe_server import FHEServer
    from src.server.mobile_engine import _fuse_n, _renorm

    rng = np.random.default_rng(20260709)

    def unit() -> np.ndarray:
        return _renorm(rng.standard_normal(128).astype(np.float32))

    tmpl = {m: unit() for m in ("ks", "accel", "gyro")}
    prb = {m: unit() for m in ("ks", "accel", "gyro")}
    Z = np.zeros(128, dtype=np.float32)

    # 512-d touch-zeroed (equal 0.25 weights, touch block == 0, at position 2/4).
    t512 = _fuse_n([tmpl["ks"], Z, tmpl["accel"], tmpl["gyro"]], [0.25] * 4)
    p512 = _fuse_n([prb["ks"], Z, prb["accel"], prb["gyro"]], [0.25] * 4)
    assert t512.shape == (512,) and p512.shape == (512,)
    assert float(np.abs(t512[128:256]).max()) == 0.0  # touch block zero (template)
    assert float(np.abs(p512[128:256]).max()) == 0.0  # touch block zero (probe)

    # 384-d drop_touch (1/3 weights over ks/accel/gyro) -- the operating geometry.
    w3 = [1 / 3, 1 / 3, 1 / 3]
    t384 = _fuse_n([tmpl["ks"], tmpl["accel"], tmpl["gyro"]], w3)
    p384 = _fuse_n([prb["ks"], prb["accel"], prb["gyro"]], w3)
    plain_sq_512 = float(np.linalg.norm(t512 - p512)) ** 2
    plain_sq_384 = float(np.linalg.norm(t384 - p384)) ** 2

    # ENCRYPTED squared distance over the 512-d touch-zeroed vectors.
    server = FHEServer(poly_degree=16384, scale_bits=40, security_level=128, embedding_dim=512)
    server.enroll_user("u", t512.astype(np.float64))
    ct_probe = server.ctx.encrypt(p512.astype(np.float64))
    fhe_sq = float(server.ctx.decrypt(server.compute_distance("u", ct_probe))[0])

    print(f"\n(a1) FHE 512-d touch-zeroed Dist^2 = {fhe_sq:.8f}")
    print(f"(a1) plaintext 512-d Dist^2      = {plain_sq_512:.8f}")
    print(f"(a1) plaintext 384-d drop_touch   = {plain_sq_384:.8f}")
    # CKKS approx: match plaintext 512-d to CKKS noise.
    assert abs(fhe_sq - plain_sq_512) < 1e-3, f"CKKS vs plaintext {abs(fhe_sq - plain_sq_512):.2e}"
    # Operating-point equivalence: 512-d touch-zeroed == 384-d drop_touch (float32).
    assert abs(plain_sq_512 - plain_sq_384) < 1e-5
    # The squared-domain verdict at τ₃² matches on both the FHE and plaintext side.
    assert (fhe_sq < _TAU3 ** 2) == (plain_sq_384 < _TAU3 ** 2)


# --------------------------------------------------------------------------
# (a2) Engine + (a3) full worker/client wire, touch-zeroed (artifact-gated).
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def enclave_engine():
    if not _have_hmog():
        pytest.skip("HMOG four-modal artifacts missing")
    from src.enclave.worker import _maybe_load_fused_engine

    eng = _maybe_load_fused_engine({"enclave": {"mobile": _mobile_cfg()}})
    assert eng is not None and eng.modalities == list(_MODS)
    return eng


@pytest.fixture(scope="module")
def ckks_ctx():
    from src.fhe.ckks_context import create_ckks_context

    return create_ckks_context(
        poly_degree=16384, scale_bits=40, security_level=128, embedding_dim=512,
    )


def test_engine_zero_touch_keeps_512d_layout_with_zero_block(enclave_engine) -> None:
    fused = enclave_engine.compute_fused_embedding(
        _synthetic_feats(1), zero_modalities=["touch"],
    )
    assert fused.shape == (512,)
    assert float(np.linalg.norm(fused)) == pytest.approx(1.0, abs=1e-5)
    # touch block (position 2 of 4) is exactly zero.
    assert float(np.abs(fused[128:256]).max()) == 0.0
    # zeroing a modality NOT configured -> loud error (index-by-name, not slice).
    with pytest.raises(ValueError, match="zero_modalities not configured"):
        enclave_engine.compute_fused_embedding(_synthetic_feats(1), zero_modalities=["camera"])


def test_engine_zero_touch_needs_no_touch_features(enclave_engine) -> None:
    """A passive probe (no touch features at all) still builds the 512-d ct."""
    feats = _synthetic_feats(2)
    del feats["touch"]
    fused = enclave_engine.compute_fused_embedding(feats, zero_modalities=["touch"])
    assert fused.shape == (512,)
    assert float(np.abs(fused[128:256]).max()) == 0.0


def test_full_wire_touch_zeroed_ckks_equals_plaintext(enclave_engine, ckks_ctx) -> None:
    """(a) end-to-end: client packs present modalities + zero_modalities header ->
    worker parses + zeroes touch -> CKKS ct; decrypted 512-d Dist^2 == plaintext."""
    from src.enclave.worker import _handle_fused_embed_and_encrypt
    from src.fhe.fhe_server import FHEServer
    from src.fhe.serialization import deserialize_ciphertext
    from src.server.enclave_client import EnclaveClient

    feats_a = _synthetic_feats(10)
    feats_b = _synthetic_feats(11)

    # Plaintext reference: touch-zeroed template + probe (engine, no CKKS).
    t_ref = enclave_engine.compute_fused_embedding(feats_a, zero_modalities=["touch"])
    p_ref = enclave_engine.compute_fused_embedding(feats_b, zero_modalities=["touch"])
    plain_sq = float(np.linalg.norm(t_ref - p_ref)) ** 2

    # Drive the real client pack -> worker parse for the PROBE (present mods only).
    client = EnclaveClient.__new__(EnclaveClient)

    def fake_exchange(op, header_extra=None, blob=b""):
        header = {"op": op, **(header_extra or {})}
        return _handle_fused_embed_and_encrypt(header, blob, enclave_engine, ckks_ctx)

    client._exchange = fake_exchange  # type: ignore[attr-defined]

    # Enrol features carry touch, but the 3-modal template zeroes it: the client
    # must DROP touch from the wire and forward zero_modalities.
    ct_t, hdr_t = client.fused_embed_and_encrypt(feats_a, zero_modalities=["touch"])
    assert hdr_t["embedding_dim"] == 512
    assert hdr_t.get("zero_modalities") == ["touch"]

    # Passive probe has no touch at all.
    probe_feats = {k: v for k, v in feats_b.items() if k != "touch"}
    ct_p, hdr_p = client.fused_embed_and_encrypt(probe_feats, zero_modalities=["touch"])
    assert hdr_p["embedding_dim"] == 512

    dec_t = np.asarray(ckks_ctx.decrypt(deserialize_ciphertext(ct_t)))[:512]
    dec_p = np.asarray(ckks_ctx.decrypt(deserialize_ciphertext(ct_p)))[:512]
    assert float(np.abs(dec_t[128:256]).max()) < 1e-2  # touch slots ~0 through CKKS
    assert float(np.abs(dec_p[128:256]).max()) < 1e-2

    # ENCRYPTED squared distance vs the plaintext touch-zeroed distance.
    server = FHEServer(poly_degree=16384, scale_bits=40, security_level=128, embedding_dim=512)
    server.enroll_user("u", t_ref.astype(np.float64))
    ct_probe = server.ctx.encrypt(p_ref.astype(np.float64))
    fhe_sq = float(server.ctx.decrypt(server.compute_distance("u", ct_probe))[0])
    print(f"\n(a) wire touch-zeroed FHE Dist^2 = {fhe_sq:.8f}  plaintext = {plain_sq:.8f}")
    assert abs(fhe_sq - plain_sq) < 1e-2


# --------------------------------------------------------------------------
# (b1) Dual-template routing over EnclaveBackedRemoteFHEServer + mocked VM 2.
# --------------------------------------------------------------------------

class _FakeClient:
    """Fake enclave RPC client that records fused calls (incl. zero_modalities)."""

    def __init__(self) -> None:
        self.fused_calls: list[dict[str, Any]] = []
        self._n = 0

    def get_public_bundle(self) -> dict[str, bytes]:
        return {"cc": b"cc", "pk": b"pk", "mult": b"mult", "rot": b"rot"}

    def get_fido_pubkey(self) -> bytes:
        return b"fido-pub"

    def get_quote(self, bind_value: bytes = b"") -> tuple[bytes, bytes, float]:
        return b"rd", b"quote", 1.0

    def fused_embed_and_encrypt(
        self, features, accel_features=None, *, zero_modalities=None,
    ) -> tuple[bytes, dict[str, Any]]:
        self._n += 1
        ct = (f"CT{self._n}".encode()) * 200
        self.fused_calls.append(
            {"features": features, "zero": list(zero_modalities or [])}
        )
        return ct, {"embedding_dim": 512, "inference_ms": 1.0,
                    "encrypt_ms": 1.0, "ct_len": len(ct)}

    def decrypt_and_judge_masked(self, ct_dist_bytes, ct_threshold_bytes, nonce_hex=None):
        return {"passed": True}, b"sig"


@pytest.fixture
def wired(monkeypatch):
    from src.fhe_remote import enclave_backed as eb

    posts: list[tuple[str, dict[str, Any]]] = []

    class _Resp:
        def __init__(self, body, status_code=200):
            self._b = body
            self.status_code = status_code
        def raise_for_status(self): pass
        def json(self): return self._b

    def fake_post(url, json=None, timeout=None):  # noqa: A002
        posts.append((url, json))
        if url.endswith("/distance"):
            return _Resp({
                "ct_b64": base64.b64encode(b"D" * 700).decode(),
                "compute_ms": 3.0,
                "ct_threshold_b64": base64.b64encode(b"T" * 1000).decode(),
                "noise_injection": True,
            })
        return _Resp({"noise_injection_enabled": True})

    def fake_get(url, timeout=None):
        return _Resp({"users": []})

    def fake_delete(url, timeout=None):
        posts.append((url, None))
        return _Resp({}, status_code=204)

    monkeypatch.setattr(eb.requests, "post", fake_post)
    monkeypatch.setattr(eb.requests, "get", fake_get)
    monkeypatch.setattr(eb.requests, "delete", fake_delete)

    client = _FakeClient()
    server = eb.EnclaveBackedRemoteFHEServer(client, "http://vm2:8001")
    posts.clear()
    return server, client, posts


def _feats() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        "keystroke": rng.random((20, 5)).astype(np.float32),
        "touch": rng.random((20, 6)).astype(np.float32),
        "accel": rng.random((30, 4)).astype(np.float32),
        "gyro": rng.random((30, 4)).astype(np.float32),
    }


def test_enroll_writes_both_templates_and_thresholds(wired) -> None:
    server, client, posts = wired
    server.enroll_mobile(
        "alice", _feats(), threshold_squared=_TAU4 ** 2, threshold_squared_3=_TAU3 ** 2,
    )
    enroll_ids = [b["user_id"] for u, b in posts if u.endswith("/enroll")]
    assert enroll_ids == ["mobile::alice", "mobile3::alice"]

    thr = {u.rsplit("/", 1)[-1]: b["threshold_squared"] for u, b in posts if "/thresholds/" in u}
    assert thr["mobile::alice"] == pytest.approx(_TAU4 ** 2)
    assert thr["mobile3::alice"] == pytest.approx(_TAU3 ** 2)

    # The mobile3 template was built touch-zeroed; the mobile one was not.
    assert client.fused_calls[0]["zero"] == []
    assert client.fused_calls[1]["zero"] == ["touch"]

    assert server.is_mobile_enrolled("alice")
    assert server.is_mobile3_enrolled("alice")


def test_enroll_without_threshold3_is_single_template(wired) -> None:
    """Back-compat: no threshold_squared_3 -> only the 4-modal template (legacy)."""
    server, client, posts = wired
    server.enroll_mobile("bob", _feats(), threshold_squared=_TAU4 ** 2)
    enroll_ids = [b["user_id"] for u, b in posts if u.endswith("/enroll")]
    assert enroll_ids == ["mobile::bob"]
    assert server.is_mobile_enrolled("bob")
    assert not server.is_mobile3_enrolled("bob")
    assert len(client.fused_calls) == 1 and client.fused_calls[0]["zero"] == []


def test_verify_routes_by_touch_presence(wired) -> None:
    server, client, posts = wired
    server.templates["mobile::carol"] = True
    server.templates["mobile3::carol"] = True

    # touch present -> mobile:: (4-modal), no zeroing.
    r4 = server.authenticate_mobile("carol", _feats(), nonce_hex="ab" * 32, touch_present=True)
    assert r4["remote_user_id"] == "mobile::carol"
    dist_ids = [b["user_id"] for u, b in posts if u.endswith("/distance")]
    assert dist_ids[-1] == "mobile::carol"
    assert client.fused_calls[-1]["zero"] == []

    # touch absent -> mobile3:: (3-modal), touch-zeroed probe.
    three = {k: v for k, v in _feats().items() if k != "touch"}
    r3 = server.authenticate_mobile("carol", three, nonce_hex="cd" * 32, touch_present=False)
    assert r3["remote_user_id"] == "mobile3::carol"
    dist_ids = [b["user_id"] for u, b in posts if u.endswith("/distance")]
    assert dist_ids[-1] == "mobile3::carol"
    assert client.fused_calls[-1]["zero"] == ["touch"]


def test_verify_3modal_unenrolled_raises(wired) -> None:
    """A legacy user with only the 4-modal template cannot do the 3-modal route."""
    server, _client, _posts = wired
    server.templates["mobile::dave"] = True  # no mobile3::dave
    with pytest.raises(KeyError):
        server.authenticate_mobile("dave", _feats(), touch_present=False)


def test_delete_mobile_purges_both_ids(wired) -> None:
    server, _client, posts = wired
    server.templates["mobile::erin"] = True
    server.templates["mobile3::erin"] = True
    posts.clear()
    server.delete_user("mobile::erin")
    deleted = [u for u, _b in posts if "/templates/" in u]
    assert any(u.endswith("/templates/mobile::erin") for u in deleted)
    assert any(u.endswith("/templates/mobile3::erin") for u in deleted)
    assert "mobile::erin" not in server.templates
    assert "mobile3::erin" not in server.templates


# --------------------------------------------------------------------------
# (b2) Host-engine dual-template round-trip (real fusion, no CKKS; artifact-gated).
# --------------------------------------------------------------------------

def test_host_engine_dual_template_symmetric_zeroing() -> None:
    if not _have_hmog():
        pytest.skip("HMOG four-modal artifacts missing")
    from src.server.mobile_engine import MobileBiometricEngine

    cfg = _mobile_cfg()
    eng = MobileBiometricEngine.from_mobile_config(cfg, device="cpu", threshold=_TAU4)

    feats = _synthetic_feats(7)
    eng.enroll("u", feats)                                  # 4-modal template
    eng.enroll("u3", feats, zero_modalities=["touch"])      # touch-zeroed template

    # Genuine self-verify: same session -> distance ~ 0 on the MATCHING route.
    d44 = eng.authenticate("u", feats)["score"]
    d33 = eng.authenticate("u3", feats, zero_modalities=["touch"])["score"]
    assert d44 < 1e-4
    assert d33 < 1e-4

    # A touch-zeroed probe against the 4-modal template is a MISMATCH: the
    # template's touch block is nonzero, the probe's is zero, so the touch slots
    # contribute and the distance is materially larger. This is exactly why the
    # route must select the matching (touch-zeroed) template.
    d43 = eng.authenticate("u", feats, zero_modalities=["touch"])["score"]
    print(f"\n(b2) host d44={d44:.6f} d33={d33:.6f} mismatch d43={d43:.6f}")
    assert d43 > 0.1
