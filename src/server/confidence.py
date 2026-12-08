"""Graded match confidence from a squared distance and threshold.

Used only by the transparent demo path. confidence = 1 - Dist^2 / (2*tau^2),
clamped to [0, 1]: a perfect match (Dist^2=0) -> 1.0, the decision boundary
(Dist^2=tau^2) -> 0.5, Dist^2 >= 2*tau^2 -> 0.0. Linear and interpretable.
"""
from __future__ import annotations


def match_confidence(dist_sq: float, threshold_sq: float) -> float:
    """Map a squared distance to a [0, 1] confidence (0.5 at the boundary)."""
    if threshold_sq <= 0.0:
        raise ValueError(f"threshold_sq must be > 0, got {threshold_sq}")
    c = 1.0 - float(dist_sq) / (2.0 * float(threshold_sq))
    if c < 0.0:
        return 0.0
    if c > 1.0:
        return 1.0
    return c
