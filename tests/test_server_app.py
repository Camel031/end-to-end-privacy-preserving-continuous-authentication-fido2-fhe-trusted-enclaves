"""Tests for FastAPI server endpoints using a temporary ONNX model."""
import numpy as np
import pytest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def onnx_model_path(tmp_path_factory) -> Path:
    """Train a tiny model and export to ONNX for server testing."""
    from src.model.transformer_encoder import TransformerBiEncoder
    from src.model.trainer import Trainer
    from src.export.onnx_export import export_model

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

    tmp_dir = tmp_path_factory.mktemp("server")
    onnx_path = tmp_dir / "model.onnx"
    export_model(model, onnx_path, sequence_length=10, num_features=5)
    return onnx_path


@pytest.fixture(scope="module")
def test_config(onnx_model_path) -> dict:
    """Config overriding model path to use temp ONNX model."""
    return {
        "data": {"sequence_length": 10, "num_features": 5},
        "model": {"embedding_dim": 16},
        "fhe": {"poly_degree": 16384, "scale_bits": 40, "security_level": 128},
        "enclave": {"model_path": str(onnx_model_path), "threshold_init": 2.0},
    }


@pytest.fixture(scope="module")
def client(test_config) -> TestClient:
    """Create a test client with mocked config."""
    with patch("src.server.app.Path") as mock_path_cls:
        import yaml

        # Make the config path return our test config
        mock_config_path = mock_path_cls.return_value
        mock_config_path.__enter__ = lambda s: s
        mock_config_path.__exit__ = lambda s, *a: None

        # Instead of mocking Path, directly initialize the server components
        from src.server import app as server_module
        from src.enclave.enclave_engine import EnclaveEngine
        from src.enclave.threshold_judge import ThresholdJudge
        from src.fhe.fhe_server import FHEServer

        cfg = test_config
        server_module._engine = EnclaveEngine(
            model_path=cfg["enclave"]["model_path"],
            embedding_dim=cfg["model"]["embedding_dim"],
            sequence_length=cfg["data"]["sequence_length"],
        )
        server_module._server = FHEServer(
            poly_degree=cfg["fhe"]["poly_degree"],
            scale_bits=cfg["fhe"]["scale_bits"],
            security_level=cfg["fhe"]["security_level"],
        )
        server_module._judge = ThresholdJudge(
            ctx=server_module._server.ctx,
            threshold=cfg["enclave"]["threshold_init"],
        )

        return TestClient(server_module.app)


def test_health(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def _realistic_keystrokes(n: int = 20, seed: int = 42) -> np.ndarray:
    """A sample that passes the enrollment-quality gate: >=16 events,
    varied integer key ids, varied timing."""
    rng = np.random.default_rng(seed)
    word = "thequickbrownfoxjumps"
    ks = np.zeros((n, 5), dtype=np.float64)
    for i in range(n):
        ks[i, 0] = 0.09 + rng.normal(0, 0.02)
        it = 0.16 + rng.normal(0, 0.04)
        ks[i, 1] = it
        ks[i, 2] = ks[i, 0] + it
        ks[i, 3] = ks[i, 0] + it
        ks[i, 4] = ord(word[i % len(word)])
    return ks


def test_enroll_and_authenticate_genuine(client: TestClient):
    keystrokes = _realistic_keystrokes()

    # Enroll
    resp = client.post(
        "/enroll", json={"user_id": "alice", "keystrokes": keystrokes.tolist()}
    )
    assert resp.status_code == 201
    assert resp.json()["status"] == "enrolled"

    # Authenticate with similar keystrokes
    live = (keystrokes + np.random.default_rng(7).normal(0, 0.005, keystrokes.shape)).tolist()
    resp = client.post("/authenticate", json={"user_id": "alice", "keystrokes": live})
    assert resp.status_code == 200
    data = resp.json()
    assert data["distance_squared"] < 2.0


def test_authenticate_unknown_user(client: TestClient):
    keystrokes = _realistic_keystrokes().tolist()
    resp = client.post("/authenticate", json={"user_id": "unknown", "keystrokes": keystrokes})
    assert resp.status_code == 404


def test_enroll_rejects_single_key_mash(client: TestClient):
    """The quality gate refuses a degenerate enrollment via the endpoint."""
    ks = _realistic_keystrokes()
    ks[:, 4] = 65.0  # every key the same
    resp = client.post(
        "/enroll", json={"user_id": "masher", "keystrokes": ks.tolist()}
    )
    assert resp.status_code == 400
    assert "distinct keys" in resp.json()["detail"]


def test_demo_verify_is_stateless(client: TestClient):
    """/authenticate/demo returns a verdict but never touches trust/lockout,
    so the impostor demonstrator can't lock out the enrolled user."""
    ks = _realistic_keystrokes(seed=11)
    client.post("/enroll", json={"user_id": "demo_u", "keystrokes": ks.tolist()})

    # Several demo verifies (some would 'fail' on a real model) must not
    # move the trust EMA or trip the lockout.
    for _ in range(6):
        r = client.post(
            "/authenticate/demo",
            json={"user_id": "demo_u", "keystrokes": ks.tolist()},
        )
        assert r.status_code == 200
        assert isinstance(r.json()["accepted"], bool)

    trust = client.get("/trust/demo_u").json()
    assert trust["trust_score"] == pytest.approx(1.0)
    assert trust["fail_streak"] == 0
    assert trust["locked"] is False


def test_demo_verify_unknown_user_404(client: TestClient):
    ks = _realistic_keystrokes().tolist()
    r = client.post("/authenticate/demo", json={"user_id": "ghost", "keystrokes": ks})
    assert r.status_code == 404


def test_demo_transparent_returns_confidence(client, monkeypatch):
    from src.server import app as m
    monkeypatch.setattr(m, "_transparent_demo_enabled", True)
    ks = _realistic_keystrokes(seed=21)
    client.post("/enroll", json={"user_id": "demo_t", "keystrokes": ks.tolist()})
    r = client.post("/authenticate/demo",
                    json={"user_id": "demo_t", "keystrokes": ks.tolist()})
    assert r.status_code == 200
    b = r.json()
    assert b["transparent"] is True
    assert 0.0 <= b["confidence"] <= 1.0
    assert b["distance_squared"] is not None
    assert b["threshold"] is not None
    assert b["margin"] == pytest.approx(b["threshold"] - b["distance_squared"], abs=1e-6)


def test_demo_threshold_override_controls_accept(client, monkeypatch):
    """A host-side _demo_threshold_squared override decides accept + the
    reported threshold/confidence, independent of the enclave's internal
    judge threshold. An absurdly strict override rejects even a genuine
    self-match."""
    from src.server import app as m
    monkeypatch.setattr(m, "_transparent_demo_enabled", True)
    monkeypatch.setattr(m, "_demo_threshold_squared", 0.02)
    ks = _realistic_keystrokes(seed=31)
    client.post("/enroll", json={"user_id": "demo_strict", "keystrokes": ks.tolist()})
    r = client.post("/authenticate/demo",
                    json={"user_id": "demo_strict", "keystrokes": ks.tolist()})
    assert r.status_code == 200
    b = r.json()
    # The override is the reported threshold (NOT the judge's 2.0), and the
    # accept decision + margin are computed against it.
    assert b["threshold"] == pytest.approx(0.02)
    assert b["accepted"] == (b["distance_squared"] < 0.02)
    assert b["margin"] == pytest.approx(0.02 - b["distance_squared"], abs=1e-6)


def test_demo_flag_off_hides_distance(client, monkeypatch):
    from src.server import app as m
    monkeypatch.setattr(m, "_transparent_demo_enabled", False)
    ks = _realistic_keystrokes(seed=22)
    client.post("/enroll", json={"user_id": "demo_off", "keystrokes": ks.tolist()})
    r = client.post("/authenticate/demo",
                    json={"user_id": "demo_off", "keystrokes": ks.tolist()})
    assert r.status_code == 200
    b = r.json()
    assert b["transparent"] is False
    assert b.get("distance_squared") is None
    assert b.get("confidence") is None
    assert client.get("/trust/demo_off").json()["trust_score"] == pytest.approx(1.0)
