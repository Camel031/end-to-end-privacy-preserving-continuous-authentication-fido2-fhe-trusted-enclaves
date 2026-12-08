import numpy as np

from src.eval.metrics import (
    build_pair_distances,
    compute_eer,
    compute_roc,
    rank1_accuracy,
)


def test_compute_eer_perfect_separation():
    genuine = np.array([0.1, 0.2, 0.15])
    impostor = np.array([0.9, 1.0, 1.1])
    eer, thr = compute_eer(genuine, impostor)
    assert eer == 0.0
    assert 0.2 <= thr <= 0.9


def test_compute_eer_complete_overlap():
    rng = np.random.default_rng(0)
    genuine = rng.normal(0.5, 0.1, 1000)
    impostor = rng.normal(0.5, 0.1, 1000)
    eer, _ = compute_eer(genuine, impostor)
    assert 0.4 < eer < 0.6


def test_compute_roc_auc_perfect():
    genuine = np.array([0.0, 0.1, 0.2])
    impostor = np.array([0.8, 0.9, 1.0])
    _, _, auc = compute_roc(genuine, impostor)
    assert auc > 0.99


def test_rank1_accuracy_obvious():
    embeddings = {
        "a": np.array([[1.0, 0.0], [0.99, 0.01], [1.01, -0.01]]),
        "b": np.array([[0.0, 1.0], [-0.01, 0.99], [0.01, 1.01]]),
    }
    correct, total = rank1_accuracy(embeddings)
    assert total == 4
    assert correct == 4


def test_build_pair_distances_counts():
    rng = np.random.default_rng(42)
    embeddings = {f"u{i}": rng.standard_normal((4, 8)) for i in range(5)}
    genuine, impostor = build_pair_distances(embeddings)
    # Per user: C(4, 2) = 6 genuine pairs; 5 users -> 30
    assert len(genuine) == 30
    # Per user: 4 other users -> 4 impostor distances; 5 users -> 20
    assert len(impostor) == 20
