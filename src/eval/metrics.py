"""Biometric verification metrics shared by training and standalone eval."""
from __future__ import annotations

import numpy as np
import torch

from src.data.feature_engineer import pad_or_truncate


def embed_session(
    model: torch.nn.Module,
    session: np.ndarray,
    sequence_length: int,
    device: str,
) -> np.ndarray:
    padded = pad_or_truncate(session, sequence_length)
    tensor = torch.from_numpy(padded).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model(tensor).cpu().numpy()[0]
    return emb


def embed_all_sessions(
    model: torch.nn.Module,
    sessions: dict[str, list[np.ndarray]],
    sequence_length: int,
    device: str,
) -> dict[str, np.ndarray]:
    """Return {user_id: array(num_sessions, embedding_dim)}."""
    model.eval()
    embeddings: dict[str, np.ndarray] = {}
    for uid, sess_list in sessions.items():
        embs = np.stack([
            embed_session(model, s, sequence_length, device)
            for s in sess_list
        ])
        embeddings[uid] = embs
    return embeddings


def build_pair_distances(
    embeddings: dict[str, np.ndarray],
    impostor_per_user: int | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute genuine and impostor L2 distance pools.

    Genuine: all intra-user pairs.
    Impostor: this user's first session vs one random session from each
    other user (subject-disjoint when `embeddings` itself is from a
    held-out user pool). If `impostor_per_user` is set, sub-sample that
    many other users instead of all.
    """
    rng = np.random.default_rng(seed)
    user_ids = sorted(embeddings.keys())
    genuine: list[float] = []
    impostor: list[float] = []

    for uid in user_ids:
        embs = embeddings[uid]
        n = len(embs)
        for i in range(n):
            for j in range(i + 1, n):
                genuine.append(float(np.linalg.norm(embs[i] - embs[j])))

        others = [u for u in user_ids if u != uid]
        if impostor_per_user is not None and len(others) > impostor_per_user:
            others = list(rng.choice(others, impostor_per_user, replace=False))
        for other in others:
            other_embs = embeddings[other]
            idx = rng.integers(0, len(other_embs))
            impostor.append(float(np.linalg.norm(embs[0] - other_embs[idx])))

    return np.asarray(genuine), np.asarray(impostor)


def compute_eer(
    genuine: np.ndarray, impostor: np.ndarray, num_thresholds: int = 5000
) -> tuple[float, float]:
    """Equal Error Rate: threshold where FAR == FRR (smallest |FAR - FRR|)."""
    if len(genuine) == 0 or len(impostor) == 0:
        return float("nan"), float("nan")
    thresholds = np.linspace(
        min(genuine.min(), impostor.min()),
        max(genuine.max(), impostor.max()),
        num_thresholds,
    )
    fars = np.array([(impostor <= t).mean() for t in thresholds])
    frrs = np.array([(genuine > t).mean() for t in thresholds])
    eer_idx = int(np.argmin(np.abs(fars - frrs)))
    eer = float((fars[eer_idx] + frrs[eer_idx]) / 2)
    return eer, float(thresholds[eer_idx])


def compute_roc(
    genuine: np.ndarray, impostor: np.ndarray, num_points: int = 500
) -> tuple[np.ndarray, np.ndarray, float]:
    """ROC curve. Lower distance = more similar = positive class."""
    thresholds = np.linspace(
        min(genuine.min(), impostor.min()),
        max(genuine.max(), impostor.max()),
        num_points,
    )
    tpr = np.array([(genuine <= t).mean() for t in thresholds])
    fpr = np.array([(impostor <= t).mean() for t in thresholds])
    order = np.argsort(fpr)
    fpr_sorted = fpr[order]
    tpr_sorted = tpr[order]
    integrate = getattr(np, "trapezoid", np.trapz)
    auc = float(integrate(tpr_sorted, fpr_sorted))
    return fpr_sorted, tpr_sorted, auc


def rank1_accuracy(embeddings: dict[str, np.ndarray]) -> tuple[int, int]:
    """Leave-one-out style: first session is the gallery, others are queries.

    Returns (correct, total).
    """
    user_ids = sorted(embeddings.keys())
    gallery_matrix = np.stack([embeddings[u][0] for u in user_ids])
    correct = 0
    total = 0
    for uid in user_ids:
        for k in range(1, len(embeddings[uid])):
            query = embeddings[uid][k]
            dists = np.linalg.norm(gallery_matrix - query, axis=1)
            pred = user_ids[int(np.argmin(dists))]
            if pred == uid:
                correct += 1
            total += 1
    return correct, total


def evaluate_verification(
    model: torch.nn.Module,
    sessions: dict[str, list[np.ndarray]],
    sequence_length: int,
    device: str,
    impostor_per_user: int | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """End-to-end verification metrics on a sessions dict.

    Returns a dict with keys:
        num_users, num_sessions, num_genuine_pairs, num_impostor_pairs,
        genuine_distance_mean, genuine_distance_std,
        impostor_distance_mean, impostor_distance_std,
        eer_percent, eer_threshold, roc_auc,
        rank1_accuracy_percent
    """
    embeddings = embed_all_sessions(model, sessions, sequence_length, device)
    genuine, impostor = build_pair_distances(embeddings, impostor_per_user, seed)
    eer, eer_thr = compute_eer(genuine, impostor)
    _, _, auc = compute_roc(genuine, impostor)
    correct, total = rank1_accuracy(embeddings)
    rank1 = (correct / total) if total else 0.0
    return {
        "num_users": len(embeddings),
        "num_sessions": int(sum(len(s) for s in sessions.values())),
        "num_genuine_pairs": int(len(genuine)),
        "num_impostor_pairs": int(len(impostor)),
        "genuine_distance_mean": float(genuine.mean()) if len(genuine) else float("nan"),
        "genuine_distance_std": float(genuine.std()) if len(genuine) else float("nan"),
        "impostor_distance_mean": float(impostor.mean()) if len(impostor) else float("nan"),
        "impostor_distance_std": float(impostor.std()) if len(impostor) else float("nan"),
        "eer_percent": eer * 100,
        "eer_threshold": eer_thr,
        "roc_auc": auc,
        "rank1_accuracy_percent": rank1 * 100,
    }
