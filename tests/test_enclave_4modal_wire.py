"""Enclave N-modal (4-modal HMOG) wire + embedding-equivalence verification.

Acceptance check for the N-modal enclave path: the enclave
fused path, generalised from 2 to N modalities, must produce the SAME fused
512-d embedding as the plaintext host ``MobileBiometricEngine`` for the same
input (embedding equivalence is the paper's own correctness criterion), and the
historical 2-modal path must still round-trip.

All CPU, no SGX: the ONNX forward + fusion and the OpenFHE CKKS encrypt/decrypt
run on plain CPU. Both engines are built from the HMOG four-modal block in
``configs/deploy_hmog.yaml`` (keystroke+touch+accel+gyro, equal 0.25 weights);
the host engine loads the torch ``best_model.pt`` checkpoints while the enclave
engine loads the exported ``encoder.onnx`` graphs, so the two differ only by
ONNX numerical tolerance (deployed parity <=1.5e-7 per modality).

Skips when the HMOG artifacts are missing so a fresh clone still passes CI.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

_HMOG_CFG = Path("configs/deploy_hmog.yaml")
_MODS = ("keystroke", "touch", "accel", "gyro")


def _mobile_cfg() -> dict:
    cfg = yaml.safe_load(_HMOG_CFG.read_text())
    return cfg["enclave"]["mobile"]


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


def _synthetic_feats(seed: int = 20260708) -> dict[str, np.ndarray]:
    """Deterministic, schema-valid raw features for the four HMOG modalities.

    Widths + key-embedding passthrough columns match the HMOG configs:
      keystroke (N, 5) col 4 = integer key id  [0, 128)
      touch     (N, 6) col 5 = integer state   [0, 4)
      accel     (N, 4) all continuous
      gyro      (N, 4) all continuous
    Row counts exceed every encoder sequence_length (64/32/128/128) so the
    multi-window mean-pool path is exercised. The SAME arrays feed both engines,
    so any divergence is purely ONNX-vs-torch, not input skew.
    """
    rng = np.random.default_rng(seed)
    ks = rng.random((200, 5)).astype(np.float32)
    ks[:, 4] = rng.integers(0, 128, size=200).astype(np.float32)
    touch = rng.random((200, 6)).astype(np.float32)
    touch[:, 5] = rng.integers(0, 4, size=200).astype(np.float32)
    accel = rng.random((400, 4)).astype(np.float32)
    gyro = rng.random((400, 4)).astype(np.float32)
    return {"keystroke": ks, "touch": touch, "accel": accel, "gyro": gyro}


@pytest.fixture(scope="module")
def engines():
    """Host (torch) + enclave (ONNX) four-modal engines from deploy_hmog.yaml."""
    if not _have_hmog():
        pytest.skip("HMOG four-modal artifacts missing")
    from src.enclave.worker import _maybe_load_fused_engine
    from src.server.mobile_engine import MobileBiometricEngine

    mobile_cfg = _mobile_cfg()
    host = MobileBiometricEngine.from_mobile_config(
        mobile_cfg, device="cpu", threshold=float(mobile_cfg["threshold"]),
    )
    enclave = _maybe_load_fused_engine({"enclave": {"mobile": mobile_cfg}})
    assert enclave is not None, "enclave fused engine failed to build from HMOG cfg"
    return host, enclave


def test_engines_are_four_modal_512d(engines) -> None:
    host, enclave = engines
    assert host.modalities == list(_MODS)
    assert enclave.modalities == list(_MODS)
    assert host.fused_dim == 512


def test_4modal_embedding_equivalence_host_vs_enclave(engines) -> None:
    """The enclave fused 512-d embedding equals the host's to <= 1e-5."""
    host, enclave = engines
    feats = _synthetic_feats()

    host_fused = host._fuse(host._embed_all(feats))  # noqa: SLF001
    enclave_fused = enclave.compute_fused_embedding(feats)

    assert host_fused.shape == (512,)
    assert enclave_fused.shape == (512,)
    assert float(np.linalg.norm(enclave_fused)) == pytest.approx(1.0, abs=1e-5)

    max_diff = float(np.abs(host_fused - enclave_fused).max())
    print(f"\n4-modal host-vs-enclave fused max abs diff = {max_diff:.3e}")
    assert max_diff <= 1e-5, f"embedding equivalence violated: max abs diff {max_diff:.3e}"


def _drive_wire(feats: dict[str, np.ndarray], enclave_engine, ctx):
    """Drive the real client packing -> worker parse -> engine -> CKKS encrypt
    path in-process (no socket), returning (response_header, ct_bytes).

    Exercises STEP 1 (enclave_client N-array header/blob) and STEP 2 (worker
    _handle_fused_embed_and_encrypt N-shape parse) end to end.
    """
    from src.enclave.worker import _handle_fused_embed_and_encrypt
    from src.server.enclave_client import EnclaveClient

    client = EnclaveClient.__new__(EnclaveClient)  # bypass __init__/connect

    def fake_exchange(op, header_extra=None, blob=b""):
        header = {"op": op, **(header_extra or {})}
        return _handle_fused_embed_and_encrypt(header, blob, enclave_engine, ctx)

    client._exchange = fake_exchange  # type: ignore[attr-defined]
    return client.fused_embed_and_encrypt(feats)


@pytest.fixture(scope="module")
def ckks_ctx():
    from src.fhe.ckks_context import create_ckks_context

    # embedding_dim=512 => rotation keys up to shift 256 (only needed by VM 2's
    # distance; encrypt here does not use them, but this mirrors the deployed
    # enclave context sizing for the 4-modal path).
    return create_ckks_context(
        poly_degree=16384, scale_bits=40, security_level=128, embedding_dim=512,
    )


def test_4modal_wire_roundtrip_encrypts_512d(engines, ckks_ctx) -> None:
    """N-array wire: 4-modal request -> worker -> CKKS ct of the 512-d fused."""
    from src.fhe.serialization import deserialize_ciphertext

    _host, enclave = engines
    feats = _synthetic_feats()
    expected = enclave.compute_fused_embedding(feats)

    ct_bytes, header = _drive_wire(feats, enclave, ckks_ctx)
    assert header["status"] == "ok"
    assert header["embedding_dim"] == 512
    assert header["ct_len"] == len(ct_bytes)

    decrypted = np.asarray(ckks_ctx.decrypt(deserialize_ciphertext(ct_bytes)))[:512]
    max_diff = float(np.abs(decrypted - expected).max())
    print(f"\n4-modal CKKS decrypt-vs-plaintext max abs diff = {max_diff:.3e}")
    assert np.allclose(decrypted, expected, atol=1e-2), f"CKKS diff {max_diff:.3e}"


def test_2modal_wire_still_roundtrips(engines, ckks_ctx) -> None:
    """N=2 must still work: a keystroke+accel request round-trips to a 256-d ct.

    Builds a fresh 2-modal enclave engine (keystroke+accel HMOG) and drives the
    same N-array wire; the fused embedding is 256-d and the worker handles it
    without any 4-modal assumption.
    """
    from src.enclave.fused_engine import FusedEnclaveEngine, OnnxModalitySpec
    from src.fhe.serialization import deserialize_ciphertext

    ks_run = Path("models/hmog_keystroke_s0")
    accel_run = Path("models/hmog_accel_s0")
    eng2 = FusedEnclaveEngine([
        OnnxModalitySpec("keystroke", ks_run / "encoder.onnx", ks_run / "scaler.pkl", 0.5),
        OnnxModalitySpec("accel", accel_run / "encoder.onnx", accel_run / "scaler.pkl", 0.5),
    ])
    assert eng2.modalities == ["keystroke", "accel"]

    all_feats = _synthetic_feats()
    feats = {"keystroke": all_feats["keystroke"], "accel": all_feats["accel"]}
    expected = eng2.compute_fused_embedding(feats)
    assert expected.shape == (256,)

    ct_bytes, header = _drive_wire(feats, eng2, ckks_ctx)
    assert header["embedding_dim"] == 256
    decrypted = np.asarray(ckks_ctx.decrypt(deserialize_ciphertext(ct_bytes)))[:256]
    assert np.allclose(decrypted, expected, atol=1e-2)


def test_legacy_2modal_header_still_parses(engines, ckks_ctx) -> None:
    """Back-compat: the worker still accepts the legacy ks_shape/accel_shape
    header (pre-N-array clients) and produces the same 2-modal embedding."""
    from src.enclave.fused_engine import FusedEnclaveEngine, OnnxModalitySpec
    from src.enclave.worker import _handle_fused_embed_and_encrypt
    from src.fhe.serialization import deserialize_ciphertext

    ks_run = Path("models/hmog_keystroke_s0")
    accel_run = Path("models/hmog_accel_s0")
    eng2 = FusedEnclaveEngine([
        OnnxModalitySpec("keystroke", ks_run / "encoder.onnx", ks_run / "scaler.pkl", 0.5),
        OnnxModalitySpec("accel", accel_run / "encoder.onnx", accel_run / "scaler.pkl", 0.5),
    ])
    all_feats = _synthetic_feats()
    ks = all_feats["keystroke"]
    accel = all_feats["accel"]
    expected = eng2.compute_fused_embedding({"keystroke": ks, "accel": accel})

    header = {
        "op": "fused_embed_and_encrypt",
        "ks_shape": list(ks.shape),
        "accel_shape": list(accel.shape),
        "dtype": "float32",
    }
    blob = ks.tobytes() + accel.tobytes()
    resp, ct_bytes = _handle_fused_embed_and_encrypt(header, blob, eng2, ckks_ctx)
    assert resp["embedding_dim"] == 256
    decrypted = np.asarray(ckks_ctx.decrypt(deserialize_ciphertext(ct_bytes)))[:256]
    assert np.allclose(decrypted, expected, atol=1e-2)
