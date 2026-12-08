"""Parity test for the enclave-side four-modal fused encoder.

``FusedEnclaveEngine`` runs the two BB-MAS tablet ONNX encoders
(keystroke + accel) and reproduces the plaintext
``MobileBiometricEngine`` fused 256-d embedding within ONNX tolerance.
Moving the fusion into the enclave must not move the operating point, so
the 9.77 % EER carries over to the in-enclave deployment.

Requires the trained checkpoints, scalers, and the exported ONNX graphs
under ``models/bbmas_tablet_{keystroke,accel}_s0/``. Skips when missing so
a fresh clone without the trained models still passes CI.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

_KS_CKPT = Path("models/bbmas_tablet_keystroke_s0/best_model.pt")
_ACCEL_CKPT = Path("models/bbmas_tablet_accel_s0/best_model.pt")
_KS_SCALER = Path("models/bbmas_tablet_keystroke_s0/scaler.pkl")
_ACCEL_SCALER = Path("models/bbmas_tablet_accel_s0/scaler.pkl")
_KS_ONNX = Path("models/bbmas_tablet_keystroke_s0/encoder.onnx")
_ACCEL_ONNX = Path("models/bbmas_tablet_accel_s0/encoder.onnx")
_KS_CFG = Path("configs/bbmas_tablet_keystroke.yaml")
_ACCEL_CFG = Path("configs/bbmas_tablet_accel.yaml")

_ARTIFACTS = (_KS_CKPT, _ACCEL_CKPT, _KS_SCALER, _ACCEL_SCALER, _KS_ONNX, _ACCEL_ONNX)


def _have_artifacts() -> bool:
    return all(p.is_file() for p in _ARTIFACTS)


def _synthetic_inputs(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic, schema-valid raw features for both modalities.

    Keystroke is (N, 5) with column 4 the integer key id (passthrough into
    the learnable ``nn.Embedding``); accel is (M, 4), all continuous. N and
    M exceed the encoder sequence lengths (64, 128) so the multi-window
    mean-pool path is exercised on both sides. Vary ``seed`` to get an
    independent (impostor-like) session.
    """
    rng = np.random.default_rng(seed)
    ks = rng.random((200, 5)).astype(np.float32)
    ks[:, 4] = rng.integers(0, 90, size=200).astype(np.float32)
    accel = rng.random((300, 4)).astype(np.float32)
    return ks, accel


@pytest.fixture(scope="module")
def mobile_fused_reference() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not _have_artifacts():
        pytest.skip("BB-MAS tablet artifacts (ckpt/scaler/onnx) missing")
    from src.server.mobile_engine import _embed, _fuse, _load_modality

    ks_state = _load_modality(_KS_CFG, _KS_CKPT, _KS_SCALER, "cpu")
    accel_state = _load_modality(_ACCEL_CFG, _ACCEL_CKPT, _ACCEL_SCALER, "cpu")
    ks, accel = _synthetic_inputs()
    ks_emb = _embed(ks, ks_state, "cpu")
    accel_emb = _embed(accel, accel_state, "cpu")
    return ks, accel, _fuse(ks_emb, accel_emb)


def test_fused_engine_matches_mobile_fused_embedding(
    mobile_fused_reference: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    ks, accel, mobile_fused = mobile_fused_reference
    from src.enclave.fused_engine import FusedEnclaveEngine

    engine = FusedEnclaveEngine(
        keystroke_onnx=_KS_ONNX,
        accel_onnx=_ACCEL_ONNX,
        keystroke_scaler=_KS_SCALER,
        accel_scaler=_ACCEL_SCALER,
    )
    fused = engine.compute_fused_embedding(ks, accel)

    assert fused.shape == (256,)
    assert float(np.linalg.norm(fused)) == pytest.approx(1.0, abs=1e-5)
    max_diff = float(np.abs(fused - mobile_fused).max())
    assert np.allclose(fused, mobile_fused, atol=1e-4), f"max abs diff {max_diff:.2e}"


def test_fused_embed_and_encrypt_handler_roundtrip(
    mobile_fused_reference: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """The worker fused op CKKS-encrypts the 256-d fused embedding.

    Decrypting the returned ciphertext (embedding_dim=256 context
    rotation keys) reproduces the FusedEnclaveEngine embedding within CKKS
    approximation noise, so the in-enclave fused path is a faithful drop-in
    for the plaintext mobile path.
    """
    ks, accel, _mobile_fused = mobile_fused_reference
    from src.enclave.fused_engine import FusedEnclaveEngine
    from src.enclave.worker import _handle_fused_embed_and_encrypt
    from src.fhe.ckks_context import create_ckks_context
    from src.fhe.serialization import deserialize_ciphertext

    ctx = create_ckks_context(
        poly_degree=16384, scale_bits=40, security_level=128, embedding_dim=256,
    )
    engine = FusedEnclaveEngine(
        keystroke_onnx=_KS_ONNX,
        accel_onnx=_ACCEL_ONNX,
        keystroke_scaler=_KS_SCALER,
        accel_scaler=_ACCEL_SCALER,
    )
    expected = engine.compute_fused_embedding(ks, accel)

    header = {
        "op": "fused_embed_and_encrypt",
        "ks_shape": list(ks.shape),
        "accel_shape": list(accel.shape),
        "dtype": "float32",
    }
    blob = ks.astype(np.float32).tobytes() + accel.astype(np.float32).tobytes()
    resp, ct_bytes = _handle_fused_embed_and_encrypt(header, blob, engine, ctx)

    assert resp["status"] == "ok"
    assert resp["embedding_dim"] == 256
    assert len(ct_bytes) > 0
    assert resp["ct_len"] == len(ct_bytes)

    ct = deserialize_ciphertext(ct_bytes)
    decrypted = ctx.decrypt(ct)[:256]
    max_diff = float(np.abs(decrypted - expected).max())
    assert np.allclose(decrypted, expected, atol=1e-2), f"max abs diff {max_diff:.2e}"


def test_maybe_load_fused_engine_from_cfg() -> None:
    """A deploy config with a ``mobile`` block builds a FusedEnclaveEngine."""
    if not _have_artifacts():
        pytest.skip("BB-MAS tablet artifacts (ckpt/scaler/onnx) missing")
    from src.enclave.fused_engine import FusedEnclaveEngine
    from src.enclave.worker import _maybe_load_fused_engine

    cfg = {
        "enclave": {
            "mobile": {
                "keystroke_onnx": str(_KS_ONNX),
                "accel_onnx": str(_ACCEL_ONNX),
                "keystroke_scaler": str(_KS_SCALER),
                "accel_scaler": str(_ACCEL_SCALER),
            }
        }
    }
    engine = _maybe_load_fused_engine(cfg)
    assert isinstance(engine, FusedEnclaveEngine)


def test_maybe_load_fused_engine_absent_returns_none() -> None:
    """No ``mobile`` block -> keystroke-only deploy, fused engine stays None."""
    from src.enclave.worker import _maybe_load_fused_engine

    assert _maybe_load_fused_engine({"enclave": {}}) is None


def test_maybe_load_fused_engine_missing_files_returns_none() -> None:
    """A ``mobile`` block pointing at absent files disables the path, not crash."""
    from src.enclave.worker import _maybe_load_fused_engine

    cfg = {
        "enclave": {
            "mobile": {
                "keystroke_onnx": "models/does-not-exist/ks.onnx",
                "accel_onnx": "models/does-not-exist/accel.onnx",
                "keystroke_scaler": "models/does-not-exist/ks.pkl",
                "accel_scaler": "models/does-not-exist/accel.pkl",
            }
        }
    }
    assert _maybe_load_fused_engine(cfg) is None


def test_enclave_fused_fhe_distance_matches_plaintext() -> None:
    """End-to-end: fused 256-d -> CKKS encrypt -> blind-server masked L2.

    The decrypted squared distance reproduces the plaintext fused squared
    distance within CKKS noise, and the squared-distance FHE verdict
    (``Dist^2 <= tau^2``) is exactly the plaintext L2 verdict
    (``||.|| <= tau``). So running the four-modal path through the protected
    pipeline preserves the 9.77 % operating point (threshold 0.359).
    """
    if not _have_artifacts():
        pytest.skip("BB-MAS tablet artifacts (ckpt/scaler/onnx) missing")
    from src.enclave.fused_engine import FusedEnclaveEngine
    from src.fhe.fhe_server import FHEServer

    engine = FusedEnclaveEngine(
        keystroke_onnx=_KS_ONNX,
        accel_onnx=_ACCEL_ONNX,
        keystroke_scaler=_KS_SCALER,
        accel_scaler=_ACCEL_SCALER,
    )
    ks_a, accel_a = _synthetic_inputs(seed=0)
    ks_b, accel_b = _synthetic_inputs(seed=1)
    fused_template = engine.compute_fused_embedding(ks_a, accel_a)
    fused_probe = engine.compute_fused_embedding(ks_b, accel_b)

    server = FHEServer(
        poly_degree=16384, scale_bits=40, security_level=128, embedding_dim=256,
    )
    server.enroll_user("u", fused_template.astype(np.float64))
    ct_probe = server.ctx.encrypt(fused_probe.astype(np.float64))
    fhe_dist_sq = float(server.ctx.decrypt(server.compute_distance("u", ct_probe))[0])

    plain_l2 = float(np.linalg.norm(fused_template - fused_probe))
    plain_dist_sq = plain_l2 ** 2
    assert abs(fhe_dist_sq - plain_dist_sq) < 0.05, (
        f"FHE Dist^2={fhe_dist_sq:.6f} vs plaintext={plain_dist_sq:.6f}"
    )

    tau = 0.358968171773016
    assert (fhe_dist_sq <= tau ** 2) == (plain_l2 <= tau)
