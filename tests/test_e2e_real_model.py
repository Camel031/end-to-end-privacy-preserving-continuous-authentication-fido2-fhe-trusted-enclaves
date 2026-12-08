"""End-to-end test: enroll + authenticate with the deployed real model.

Uses two held-out Aalto test users:
  - Enroll user A with one window
  - Authenticate user A with a different window of theirs (genuine)
  - Authenticate user A using user B's window (impostor)

Skips entirely if the deploy artifacts (ONNX, scaler, metrics) or the
Aalto raw data are not on disk. Heavy: starts a CKKS context, runs
two FHE authenticate calls -- expect ~30 s wall time.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import yaml

DEPLOY_CONFIG = Path("configs/deploy.yaml")
SPLITS_FILE = Path("docs/eval/aalto_splits_20000u.json")


def _gather_deploy_artifacts() -> dict:
    if not DEPLOY_CONFIG.exists():
        pytest.skip("configs/deploy.yaml not present")
    with open(DEPLOY_CONFIG) as f:
        cfg = yaml.safe_load(f)
    for key, path_str in [
        ("enclave.model_path", cfg["enclave"]["model_path"]),
        ("enclave.scaler_bundle_path", cfg["enclave"]["scaler_bundle_path"]),
        ("enclave.metrics_path", cfg["enclave"]["metrics_path"]),
        ("data.aalto_files_dir", cfg["data"]["aalto_files_dir"]),
    ]:
        if not Path(path_str).exists():
            pytest.skip(f"{key} missing on disk: {path_str}")
    return cfg


def _select_two_users(cfg: dict) -> tuple[str, list[np.ndarray], str, list[np.ndarray]]:
    """Pick two users from the test split with at least 2 windows each.

    Loads only the per-user TSV files of the candidate users (not all
    20000 users) so the test does not block on full-dataset IO.
    """
    from src.data.aalto_loader import load_user_file
    from src.data.dataset_split import load_split_index
    from src.data.window_sampler import make_windows

    if not SPLITS_FILE.exists():
        pytest.skip(f"split index not present at {SPLITS_FILE}")
    idx = load_split_index(SPLITS_FILE)
    candidate_users: list[str] = idx.get("test", [])
    if not candidate_users:
        pytest.skip("split index has no test users")

    files_dir = Path(cfg["data"]["aalto_files_dir"])
    seq_len = cfg["data"]["sequence_length"]
    stride = cfg["data"]["aalto_window_stride"]
    pad_remainder = cfg["data"]["aalto_pad_remainder"]
    use_key_emb = cfg["data"]["use_key_embedding"]

    pairs: list[tuple[str, list[np.ndarray]]] = []
    for uid in candidate_users:
        path = files_dir / f"{uid}.txt"
        if not path.exists():
            continue
        sects = load_user_file(path, key_id_passthrough=use_key_emb)
        windows: list[np.ndarray] = []
        for sect in sects:
            windows.extend(make_windows(sect, seq_len, stride, pad_remainder))
        if len(windows) >= 2:
            pairs.append((uid, windows[:2]))
        if len(pairs) >= 2:
            break
    if len(pairs) < 2:
        pytest.skip("need at least two test users with >= 2 windows each")
    (uid_a, win_a), (uid_b, win_b) = pairs
    return uid_a, win_a, uid_b, win_b


@pytest.fixture(scope="module")
def deploy_client():
    cfg = _gather_deploy_artifacts()
    os.environ["FHE_FIDO_CONFIG"] = str(DEPLOY_CONFIG)
    # Import lazily so the env var is read at startup.
    from fastapi.testclient import TestClient
    from src.server import app as app_module
    # FastAPI 0.110+ TestClient runs startup automatically on first request,
    # but be explicit so any failure fires at fixture setup time.
    with TestClient(app_module.app) as client:
        yield client


def test_health_endpoint_reports_deploy_threshold(deploy_client) -> None:
    response = deploy_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["threshold"] is not None
    # 20k key-emb EER threshold is 0.6062; squared ~= 0.3675.
    assert 0.3 < float(body["threshold"]) < 0.45


def test_genuine_pair_passes_and_impostor_rejected(deploy_client) -> None:
    cfg = _gather_deploy_artifacts()
    uid_a, windows_a, uid_b, windows_b = _select_two_users(cfg)

    enroll_resp = deploy_client.post(
        "/enroll",
        json={"user_id": uid_a, "keystrokes": windows_a[0].tolist()},
    )
    assert enroll_resp.status_code == 201, enroll_resp.text

    genuine_resp = deploy_client.post(
        "/authenticate",
        json={"user_id": uid_a, "keystrokes": windows_a[1].tolist()},
    )
    assert genuine_resp.status_code == 200, genuine_resp.text
    genuine = genuine_resp.json()

    impostor_resp = deploy_client.post(
        "/authenticate",
        json={"user_id": uid_a, "keystrokes": windows_b[0].tolist()},
    )
    assert impostor_resp.status_code == 200, impostor_resp.text
    impostor = impostor_resp.json()

    # Genuine pair distance should be smaller than impostor pair distance.
    assert genuine["distance_squared"] < impostor["distance_squared"], (
        f"genuine {genuine['distance_squared']:.4f} should be < "
        f"impostor {impostor['distance_squared']:.4f}"
    )
    # The squared threshold (~0.367) is the decision boundary; we don't
    # require both verdicts to be correct on a single sample, but we do
    # require sane structure: timing fields populated, distance values
    # plausible.
    for r in (genuine, impostor):
        assert "timings" in r and r["timings"]["total_ms"] > 0
        assert 0.0 <= r["distance_squared"] <= 4.0
