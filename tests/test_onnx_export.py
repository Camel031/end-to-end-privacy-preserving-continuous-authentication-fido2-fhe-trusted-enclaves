import torch
import numpy as np
import pytest
from pathlib import Path


def test_export_to_onnx(tmp_path: Path):
    from src.model.transformer_encoder import TransformerBiEncoder
    from src.export.onnx_export import export_model

    model = TransformerBiEncoder(
        num_features=5, d_model=32, n_heads=4, n_layers=1,
        d_ff=64, dropout=0.0, embedding_dim=16,
    )

    onnx_path = tmp_path / "test_model.onnx"
    export_model(model, onnx_path, sequence_length=10, num_features=5)

    assert onnx_path.exists()
    assert onnx_path.stat().st_size > 0


def test_onnx_inference_matches_pytorch(tmp_path: Path):
    from src.model.transformer_encoder import TransformerBiEncoder
    from src.export.onnx_export import export_model, run_onnx_inference

    model = TransformerBiEncoder(
        num_features=5, d_model=32, n_heads=4, n_layers=1,
        d_ff=64, dropout=0.0, embedding_dim=16,
    )
    model.eval()

    onnx_path = tmp_path / "test_model.onnx"
    export_model(model, onnx_path, sequence_length=10, num_features=5)

    x = np.random.randn(1, 10, 5).astype(np.float32)

    with torch.no_grad():
        pt_result = model(torch.from_numpy(x)).numpy()

    onnx_result = run_onnx_inference(onnx_path, x)

    np.testing.assert_allclose(pt_result, onnx_result, atol=1e-4, rtol=1e-4)


def test_onnx_output_is_l2_normalized(tmp_path: Path):
    from src.model.transformer_encoder import TransformerBiEncoder
    from src.export.onnx_export import export_model, run_onnx_inference

    model = TransformerBiEncoder(
        num_features=5, d_model=32, n_heads=4, n_layers=1,
        d_ff=64, dropout=0.0, embedding_dim=16,
    )

    onnx_path = tmp_path / "test_model.onnx"
    export_model(model, onnx_path, sequence_length=10, num_features=5)

    x = np.random.randn(4, 10, 5).astype(np.float32)
    result = run_onnx_inference(onnx_path, x)

    norms = np.linalg.norm(result, axis=1)
    np.testing.assert_allclose(norms, np.ones(4), atol=1e-4)
