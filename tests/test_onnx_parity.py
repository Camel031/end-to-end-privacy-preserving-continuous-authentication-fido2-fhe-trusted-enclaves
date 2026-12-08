"""Cross-framework parity tests for the encoder ONNX export.

`test_onnx_export.py` already covers the legacy (no key embedding)
path. These tests focus on the new `key_vocab_size > 0` path that
splits the input into a Linear over timing features and an Embedding
lookup over the integer key id. ONNX op-set 18 supports the `Gather`
op produced by `nn.Embedding`, so PyTorch and ONNXRuntime should agree
within float32 precision.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.export.onnx_export import (
    export_model,
    run_onnx_inference,
    verify_onnx_parity,
)
from src.model.transformer_encoder import TransformerBiEncoder


def _build_small_keyemb_model(key_vocab_size: int = 95) -> TransformerBiEncoder:
    """Tiny model with the key embedding path enabled."""
    model = TransformerBiEncoder(
        num_features=5,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        dropout=0.0,
        embedding_dim=16,
        key_vocab_size=key_vocab_size,
    )
    model.eval()
    return model


def test_keyemb_export_creates_file(tmp_path: Path) -> None:
    model = _build_small_keyemb_model()
    onnx_path = tmp_path / "keyemb_small.onnx"
    export_model(model, onnx_path, sequence_length=8, num_features=5)
    assert onnx_path.exists()
    assert onnx_path.stat().st_size > 0


def test_keyemb_pytorch_onnx_parity_via_helper(tmp_path: Path) -> None:
    """verify_onnx_parity should report max_abs_diff < 1e-5."""
    model = _build_small_keyemb_model()
    onnx_path = tmp_path / "keyemb_parity.onnx"
    export_model(model, onnx_path, sequence_length=8, num_features=5)
    result = verify_onnx_parity(
        model, onnx_path, sequence_length=8, num_features=5, atol=1e-5,
    )
    assert result["passed"], (
        f"Parity failed: max_abs_diff={result['max_abs_diff']:.3e} "
        f"mean_abs_diff={result['mean_abs_diff']:.3e}"
    )
    for n in result["pt_norms"]:
        assert n == pytest.approx(1.0, abs=1e-5)
    for n in result["ort_norms"]:
        assert n == pytest.approx(1.0, abs=1e-5)


def test_keyemb_manual_realistic_input(tmp_path: Path) -> None:
    """Hand-build a realistic input and check shape + L2 norm + parity."""
    model = _build_small_keyemb_model(key_vocab_size=95)
    onnx_path = tmp_path / "keyemb_manual.onnx"
    export_model(model, onnx_path, sequence_length=16, num_features=5)

    rng = np.random.default_rng(7)
    timing = rng.uniform(0.0, 1.0, size=(4, 16, 4)).astype(np.float32)
    key_ids = rng.integers(0, 95, size=(4, 16, 1)).astype(np.float32)
    x = np.concatenate([timing, key_ids], axis=-1)

    with torch.no_grad():
        pt_out = model(torch.from_numpy(x)).numpy()
    ort_out = run_onnx_inference(onnx_path, x)

    assert pt_out.shape == (4, 16)
    np.testing.assert_allclose(pt_out, ort_out, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        np.linalg.norm(pt_out, axis=1), np.ones(4), atol=1e-5,
    )
    np.testing.assert_allclose(
        np.linalg.norm(ort_out, axis=1), np.ones(4), atol=1e-5,
    )


def test_keyemb_padding_position_invariance(tmp_path: Path) -> None:
    """Trailing zero-rows are padding and must not change the embedding."""
    model = _build_small_keyemb_model(key_vocab_size=95)
    onnx_path = tmp_path / "keyemb_padding.onnx"
    export_model(model, onnx_path, sequence_length=16, num_features=5)

    rng = np.random.default_rng(11)
    base = rng.uniform(0.0, 1.0, size=(2, 8, 4)).astype(np.float32)
    keys = rng.integers(1, 95, size=(2, 8, 1)).astype(np.float32)
    real = np.concatenate([base, keys], axis=-1)
    padded = np.zeros((2, 16, 5), dtype=np.float32)
    padded[:, :8, :] = real

    ort_real = run_onnx_inference(
        onnx_path,
        np.concatenate([real, np.zeros((2, 8, 5), dtype=np.float32)], axis=1),
    )
    ort_padded = run_onnx_inference(onnx_path, padded)
    np.testing.assert_allclose(ort_real, ort_padded, atol=1e-5, rtol=1e-5)


def test_legacy_path_parity_helper_still_works(tmp_path: Path) -> None:
    """`verify_onnx_parity` should also work when key_vocab_size == 0."""
    model = TransformerBiEncoder(
        num_features=5, d_model=32, n_heads=4, n_layers=1,
        d_ff=64, dropout=0.0, embedding_dim=16,
    )
    model.eval()
    onnx_path = tmp_path / "legacy.onnx"
    export_model(model, onnx_path, sequence_length=10, num_features=5)
    result = verify_onnx_parity(
        model, onnx_path, sequence_length=10, num_features=5, atol=1e-5,
    )
    assert result["passed"]
