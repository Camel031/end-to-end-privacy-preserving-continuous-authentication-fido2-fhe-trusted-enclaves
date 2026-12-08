import ctypes
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.fhe.ckks_context import CKKSContext


@dataclass
class JudgmentResult:
    """Result of threshold comparison inside TEE."""
    passed: bool
    distance_squared: float


class ThresholdJudge:
    """FHE decryption + threshold comparison, designed to run inside SGX Enclave.

    Decrypts [[Dist^2]], compares against `threshold` (also in squared
    units), produces a binary decision. The training pipeline reports
    `eer_threshold` in raw L2 distance units (see `src/eval/metrics.py`
    `build_pair_distances`), so callers that load that value via
    `from_metrics_file` get the automatic square conversion.
    """

    def __init__(self, ctx: CKKSContext, threshold: float) -> None:
        self._ctx = ctx
        self._threshold = threshold

    @property
    def threshold(self) -> float:
        """Threshold value used for comparison (in the same unit as the FHE output)."""
        return self._threshold

    @classmethod
    def from_metrics_file(
        cls, ctx: CKKSContext, metrics_path: Path | str,
    ) -> "ThresholdJudge":
        """Build a judge with threshold = eer_threshold ** 2 from a metrics.json.

        The metrics JSON stores `eer_threshold` in raw L2 distance space.
        The FHE pipeline returns ciphertext distance SQUARED, so the
        threshold is squared on load to keep the comparison in matching
        units.
        """
        path = Path(metrics_path)
        with open(path) as f:
            metrics = json.load(f)
        if "eer_threshold" not in metrics:
            raise KeyError(
                f"metrics file {path} is missing required key 'eer_threshold'"
            )
        l2_threshold = float(metrics["eer_threshold"])
        return cls(ctx=ctx, threshold=l2_threshold ** 2)

    def judge(self, ct_distance: Any) -> JudgmentResult:
        """Decrypt distance ciphertext and compare against threshold."""
        decrypted = self._ctx.decrypt(ct_distance)
        dist_sq = float(decrypted[0])
        passed = dist_sq < self._threshold
        return JudgmentResult(passed=passed, distance_squared=dist_sq)

    @staticmethod
    def _secure_clear(array: np.ndarray) -> None:
        """Securely zero out memory (equivalent to memset_s in C)."""
        ptr = array.ctypes.data_as(ctypes.POINTER(ctypes.c_char))
        ctypes.memset(ptr, 0, array.nbytes)
