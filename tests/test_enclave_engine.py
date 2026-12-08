import numpy as np
import pytest
from pathlib import Path


@pytest.fixture
def onnx_model_path(tmp_path: Path) -> Path:
    """Create a tiny ONNX model for testing."""
    from src.model.transformer_encoder import TransformerBiEncoder
    from src.export.onnx_export import export_model

    model = TransformerBiEncoder(
        num_features=5, d_model=32, n_heads=4, n_layers=1,
        d_ff=64, dropout=0.0, embedding_dim=16,
    )
    path = tmp_path / "test_model.onnx"
    export_model(model, path, sequence_length=10, num_features=5)
    return path


def test_enclave_engine_init(onnx_model_path: Path):
    from src.enclave.enclave_engine import EnclaveEngine

    engine = EnclaveEngine(model_path=onnx_model_path, embedding_dim=16)
    assert engine is not None


def test_enclave_engine_inference(onnx_model_path: Path):
    from src.enclave.enclave_engine import EnclaveEngine

    engine = EnclaveEngine(model_path=onnx_model_path, embedding_dim=16)

    raw_features = np.random.randn(10, 5).astype(np.float32)
    embedding = engine.compute_embedding(raw_features)

    assert embedding.shape == (16,)
    norm = np.linalg.norm(embedding)
    assert abs(norm - 1.0) < 1e-4


def test_enclave_engine_preprocess(onnx_model_path: Path):
    from src.enclave.enclave_engine import EnclaveEngine

    engine = EnclaveEngine(model_path=onnx_model_path, embedding_dim=16)

    raw_features = np.random.randn(10, 5).astype(np.float32)
    preprocessed = engine.preprocess(raw_features)

    assert preprocessed.min() >= -0.01
    assert preprocessed.max() <= 1.01
