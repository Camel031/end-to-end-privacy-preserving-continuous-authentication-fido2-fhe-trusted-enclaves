import numpy as np
import pytest
from pathlib import Path


@pytest.fixture(scope="module")
def trained_model_path(tmp_path_factory) -> Path:
    """Train a tiny model and export to ONNX for e2e testing."""
    import torch

    from src.model.transformer_encoder import TransformerBiEncoder
    from src.model.trainer import Trainer
    from src.export.onnx_export import export_model

    # Seed every source of randomness in the fixture so the trained
    # model -- and therefore the genuine/impostor distances the e2e
    # assertions depend on -- is reproducible. Without this the tiny
    # untrained model varied per run and test_e2e_impostor_rejected
    # flaked when the 16-d embeddings collapsed and the impostor
    # distance dipped below 0.01.
    np.random.seed(0)
    torch.manual_seed(0)

    model = TransformerBiEncoder(
        num_features=5, d_model=32, n_heads=4, n_layers=1,
        d_ff=64, dropout=0.0, embedding_dim=16,
    )

    sessions = {
        f"u{i}": [np.random.randn(10, 5).astype(np.float32) for _ in range(20)]
        for i in range(5)
    }

    trainer = Trainer(
        model=model, sessions=sessions, sequence_length=10,
        batch_size=8, learning_rate=0.001, triplet_margin=1.0, device="cpu",
    )
    for _ in range(3):
        trainer.train_one_epoch()

    tmp_dir = tmp_path_factory.mktemp("e2e")
    onnx_path = tmp_dir / "model.onnx"
    export_model(model, onnx_path, sequence_length=10, num_features=5)
    return onnx_path


def test_e2e_enrollment_and_genuine_auth(trained_model_path: Path):
    """Full pipeline: enrollment -> genuine user -> should PASS."""
    from src.enclave.enclave_engine import EnclaveEngine
    from src.enclave.threshold_judge import ThresholdJudge
    from src.fhe.fhe_server import FHEServer

    engine = EnclaveEngine(model_path=trained_model_path, embedding_dim=16)
    server = FHEServer(poly_degree=16384, scale_bits=40, security_level=128)

    np.random.seed(42)
    user_data = np.random.randn(10, 5).astype(np.float32)
    template_embedding = engine.compute_embedding(user_data)

    server.enroll_user("alice", template_embedding.astype(np.float64))

    live_data = user_data + np.random.randn(10, 5).astype(np.float32) * 0.01
    live_embedding = engine.compute_embedding(live_data)

    ct_live = server.ctx.encrypt(live_embedding.astype(np.float64))
    ct_dist = server.compute_distance("alice", ct_live)

    judge = ThresholdJudge(ctx=server.ctx, threshold=2.0)
    result = judge.judge(ct_dist)

    assert result.distance_squared < 2.0, (
        f"Distance {result.distance_squared:.4f} too large for genuine user"
    )


def test_e2e_impostor_rejected(trained_model_path: Path):
    """Full pipeline: enrollment -> different user -> should have larger distance."""
    from src.enclave.enclave_engine import EnclaveEngine
    from src.enclave.threshold_judge import ThresholdJudge
    from src.fhe.fhe_server import FHEServer

    engine = EnclaveEngine(model_path=trained_model_path, embedding_dim=16)
    server = FHEServer(poly_degree=16384, scale_bits=40, security_level=128)

    np.random.seed(42)
    alice_data = np.random.randn(10, 5).astype(np.float32)
    alice_embedding = engine.compute_embedding(alice_data)
    server.enroll_user("alice", alice_embedding.astype(np.float64))

    np.random.seed(999)
    bob_data = np.random.randn(10, 5).astype(np.float32)
    bob_embedding = engine.compute_embedding(bob_data)

    ct_live = server.ctx.encrypt(bob_embedding.astype(np.float64))
    ct_dist = server.compute_distance("alice", ct_live)

    judge = ThresholdJudge(ctx=server.ctx, threshold=0.1)
    result = judge.judge(ct_dist)

    assert result.distance_squared > 0.01, (
        "Impostor distance suspiciously small"
    )


def test_e2e_fhe_preserves_distance_accuracy(trained_model_path: Path):
    """Verify FHE distance matches plaintext distance within tolerance."""
    from src.enclave.enclave_engine import EnclaveEngine
    from src.fhe.fhe_server import FHEServer

    engine = EnclaveEngine(model_path=trained_model_path, embedding_dim=16)
    server = FHEServer(poly_degree=16384, scale_bits=40, security_level=128)

    v1 = engine.compute_embedding(np.random.randn(10, 5).astype(np.float32))
    v2 = engine.compute_embedding(np.random.randn(10, 5).astype(np.float32))

    plaintext_dist = float(np.sum((v1 - v2) ** 2))

    server.enroll_user("test", v1.astype(np.float64))
    ct_live = server.ctx.encrypt(v2.astype(np.float64))
    ct_dist = server.compute_distance("test", ct_live)
    fhe_dist = server.ctx.decrypt(ct_dist)[0]

    assert abs(fhe_dist - plaintext_dist) < 0.01, (
        f"FHE dist={fhe_dist:.6f} vs plaintext dist={plaintext_dist:.6f}"
    )
