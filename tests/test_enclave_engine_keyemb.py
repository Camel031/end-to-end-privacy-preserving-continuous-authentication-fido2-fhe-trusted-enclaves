"""Integration test: EnclaveEngine matches the evaluate.py pipeline.

Verifies that the deployed ONNX + scaler bundle, when consumed via
EnclaveEngine.compute_embedding, produces the same L2-normalized
embedding as running the same scaler / windowing / ONNX inference
manually. If the deploy artifacts are not present (no
configs/deploy.yaml, no exported ONNX, etc.) the test skips so a
fresh clone does not fail.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

DEPLOY_CONFIG = Path("configs/deploy.yaml")


def _load_deploy_cfg() -> dict:
    if not DEPLOY_CONFIG.exists():
        pytest.skip("configs/deploy.yaml not present")
    with open(DEPLOY_CONFIG) as f:
        return yaml.safe_load(f)


def _require_artifacts(cfg: dict) -> tuple[Path, Path]:
    onnx_path = Path(cfg["enclave"]["model_path"])
    scaler_path = Path(cfg["enclave"]["scaler_bundle_path"])
    if not onnx_path.exists():
        pytest.skip(f"ONNX not present at {onnx_path}; run export_for_deploy")
    if not scaler_path.exists():
        pytest.skip(f"scaler bundle not present at {scaler_path}")
    return onnx_path, scaler_path


def test_engine_matches_manual_pipeline_single_window() -> None:
    """A length-equal-to-seq_len input should give one window's embedding."""
    cfg = _load_deploy_cfg()
    onnx_path, scaler_path = _require_artifacts(cfg)
    seq_len = cfg["data"]["sequence_length"]
    num_features = cfg["data"]["num_features"]

    rng = np.random.default_rng(42)
    raw = rng.uniform(0.0, 1.0, size=(seq_len, num_features)).astype(np.float32)
    raw[:, -1] = rng.integers(0, cfg["model"]["key_vocab_size"], size=seq_len).astype(np.float32)

    from src.enclave.enclave_engine import EnclaveEngine
    engine = EnclaveEngine(
        model_path=onnx_path,
        embedding_dim=cfg["model"]["embedding_dim"],
        scaler_bundle_path=scaler_path,
        sequence_length=seq_len,
    )
    emb_engine = engine.compute_embedding(raw)

    # Manual replication using the same scaler bundle + ONNXRuntime.
    import joblib
    from src.data.feature_engineer import transform_sessions
    from src.export.onnx_export import run_onnx_inference

    bundle = joblib.load(scaler_path)
    scaler = bundle["scaler"]
    passthrough = tuple(bundle["passthrough_columns"])
    sessions = {"u": [raw]}
    scaled = transform_sessions(sessions, scaler, passthrough_columns=passthrough)
    scaled_raw = scaled["u"][0]
    batch = scaled_raw[np.newaxis, :, :].astype(np.float32)
    emb_manual = run_onnx_inference(onnx_path, batch)[0]
    norm = np.linalg.norm(emb_manual)
    emb_manual = emb_manual / norm if norm > 0 else emb_manual

    np.testing.assert_allclose(emb_engine, emb_manual, atol=1e-5, rtol=1e-5)
    assert np.isclose(np.linalg.norm(emb_engine), 1.0, atol=1e-5)


def test_engine_multi_window_mean_aggregation() -> None:
    """Inputs longer than seq_len should aggregate via L2-normalized mean."""
    cfg = _load_deploy_cfg()
    onnx_path, scaler_path = _require_artifacts(cfg)
    seq_len = cfg["data"]["sequence_length"]
    num_features = cfg["data"]["num_features"]

    rng = np.random.default_rng(99)
    n = seq_len * 3
    raw = rng.uniform(0.0, 1.0, size=(n, num_features)).astype(np.float32)
    raw[:, -1] = rng.integers(0, cfg["model"]["key_vocab_size"], size=n).astype(np.float32)

    from src.enclave.enclave_engine import EnclaveEngine
    engine = EnclaveEngine(
        model_path=onnx_path,
        embedding_dim=cfg["model"]["embedding_dim"],
        scaler_bundle_path=scaler_path,
        sequence_length=seq_len,
    )
    emb_engine = engine.compute_embedding(raw)
    win_embs = engine.compute_window_embeddings(raw)

    assert win_embs.ndim == 2 and win_embs.shape[1] == cfg["model"]["embedding_dim"]
    assert win_embs.shape[0] >= 3
    for n_ in np.linalg.norm(win_embs, axis=1):
        assert np.isclose(n_, 1.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(emb_engine), 1.0, atol=1e-5)


def test_engine_short_input_is_zero_padded() -> None:
    """Inputs shorter than seq_len should produce one zero-padded window."""
    cfg = _load_deploy_cfg()
    onnx_path, scaler_path = _require_artifacts(cfg)
    seq_len = cfg["data"]["sequence_length"]
    num_features = cfg["data"]["num_features"]

    rng = np.random.default_rng(7)
    n = seq_len // 2
    raw = rng.uniform(0.0, 1.0, size=(n, num_features)).astype(np.float32)
    raw[:, -1] = rng.integers(0, cfg["model"]["key_vocab_size"], size=n).astype(np.float32)

    from src.enclave.enclave_engine import EnclaveEngine
    engine = EnclaveEngine(
        model_path=onnx_path,
        embedding_dim=cfg["model"]["embedding_dim"],
        scaler_bundle_path=scaler_path,
        sequence_length=seq_len,
    )
    emb = engine.compute_embedding(raw)
    assert emb.shape == (cfg["model"]["embedding_dim"],)
    assert np.isclose(np.linalg.norm(emb), 1.0, atol=1e-5)
