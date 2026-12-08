"""Enclave-side N-modal fused encoder (keystroke + accel [+ touch + gyro]).

Runs the BB-MAS tablet ONNX encoders inside the SGX enclave trust boundary
and produces the concat-renormalise fused embedding that the plaintext
``MobileBiometricEngine`` computes in the host process, so the mobile path
runs through the same FHE/attestation pipeline as the keystroke path.

The per-modality embed and the fusion replicate ``src/server/mobile_engine.py``
exactly (this module reuses that module's ``_fuse_n`` / ``_renorm``); only the
forward pass switches from PyTorch to ONNXRuntime, so the fused embedding
matches to ONNX numerical tolerance. The historical 2-modal deployment is the
special case [keystroke(0.7), accel(0.3)]; weights come from config, so adding,
dropping, or down-weighting a modality is a config change, not a code change
(and, since the weights are no longer enclave constants, not a new MRENCLAVE).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort

from src.data.feature_engineer import transform_sessions
from src.data.window_sampler import make_windows
from src.server.mobile_engine import _fuse_n, _renorm

# Historical 2-modal concat-fusion weights (used only by the legacy 2-modal
# constructor; the general path takes weights per OnnxModalitySpec).
_KEYSTROKE_WEIGHT = 0.7
_ACCEL_WEIGHT = 0.3


@dataclass
class _ModalityOnnx:
    """ONNX session plus the windowing/scaling knobs for one modality."""
    session: ort.InferenceSession
    scaler: Any  # sklearn MinMaxScaler
    passthrough_columns: tuple[int, ...]
    sequence_length: int
    stride: int
    pad_remainder: bool
    num_features: int
    weight: float


@dataclass
class OnnxModalitySpec:
    """One modality's ONNX encoder + scaler + fusion weight (fusion order)."""
    name: str
    onnx: Path
    scaler: Path
    weight: float


def _load_modality_onnx(onnx_path: Path | str, scaler_path: Path | str,
                        weight: float) -> _ModalityOnnx:
    """Hydrate one ONNX encoder + its scaler bundle from disk.

    The scaler bundle carries every windowing knob the mobile engine reads,
    so no config file is needed here.
    """
    bundle = joblib.load(scaler_path)
    return _ModalityOnnx(
        session=ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"],
        ),
        scaler=bundle["scaler"],
        passthrough_columns=tuple(bundle.get("passthrough_columns", ())),
        sequence_length=int(bundle["sequence_length"]),
        stride=int(bundle["stride"]),
        pad_remainder=bool(bundle.get("pad_remainder", True)),
        num_features=int(bundle["num_features"]),
        weight=float(weight),
    )


def _embed_onnx(features: np.ndarray, state: _ModalityOnnx) -> np.ndarray:
    """Window-pad -> scale -> ONNX forward -> mean-pool -> L2-normalise.

    Mirrors ``src/server/mobile_engine.py::_embed``; the ONNX graph already
    L2-normalises each per-window embedding, so we average across windows and
    renormalise.
    """
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(
            f"expected 2D (n_events, num_features) features, got shape {arr.shape}"
        )
    if arr.shape[1] != state.num_features:
        raise ValueError(
            f"feature width mismatch: got {arr.shape[1]}, expected {state.num_features}"
        )
    wins = make_windows(arr, state.sequence_length, state.stride, state.pad_remainder)
    if not wins:
        raise ValueError(
            f"no windows produced (got {arr.shape[0]} events, "
            f"need >= {state.sequence_length} or pad_remainder=True)"
        )
    scaled = transform_sessions(
        {"_": wins}, state.scaler, passthrough_columns=state.passthrough_columns,
    )["_"]
    x = np.stack(scaled, axis=0).astype(np.float32)
    embs = state.session.run(["encoded"], {"input": x})[0]
    pooled = embs.mean(axis=0)
    return _renorm(pooled)


class FusedEnclaveEngine:
    """N-modality fused encoder for the in-enclave path.

    ``compute_fused_embedding`` returns the concat-renormalise fused vector
    (``normalize(concat(w_i * e_i))``) that the downstream CKKS pipeline
    encrypts. The fused vector is identical (to ONNX tolerance) to the
    plaintext ``MobileBiometricEngine`` output, so the verdict operating point
    is unchanged. Accepts either an ordered ``OnnxModalitySpec`` list or the
    legacy 2-modal keyword arguments.
    """

    def __init__(
        self,
        modalities: list[OnnxModalitySpec] | None = None,
        *,
        keystroke_onnx: Path | str | None = None,
        accel_onnx: Path | str | None = None,
        keystroke_scaler: Path | str | None = None,
        accel_scaler: Path | str | None = None,
        keystroke_weight: float = _KEYSTROKE_WEIGHT,
        accel_weight: float = _ACCEL_WEIGHT,
    ) -> None:
        if modalities is None:
            if keystroke_onnx is None or accel_onnx is None:
                raise ValueError("provide either `modalities` or the 2-modal kwargs")
            modalities = [
                OnnxModalitySpec("keystroke", Path(keystroke_onnx),
                                 Path(keystroke_scaler), keystroke_weight),
                OnnxModalitySpec("accel", Path(accel_onnx),
                                 Path(accel_scaler), accel_weight),
            ]
        if not modalities:
            raise ValueError("at least one modality is required")

        self._names: list[str] = []
        self._states: dict[str, _ModalityOnnx] = {}
        for spec in modalities:
            for label, p in (("onnx", spec.onnx), ("scaler", spec.scaler)):
                if not Path(p).is_file():
                    raise FileNotFoundError(f"missing {spec.name} {label}: {p}")
            self._names.append(spec.name)
            self._states[spec.name] = _load_modality_onnx(
                spec.onnx, spec.scaler, spec.weight,
            )

    @property
    def modalities(self) -> list[str]:
        return list(self._names)

    @property
    def weights(self) -> dict[str, float]:
        return {n: self._states[n].weight for n in self._names}

    @property
    def keystroke_weight(self) -> float:
        return self._states["keystroke"].weight if "keystroke" in self._states else _KEYSTROKE_WEIGHT

    @property
    def accel_weight(self) -> float:
        return self._states["accel"].weight if "accel" in self._states else _ACCEL_WEIGHT

    def _fuse(self, embs: dict[str, np.ndarray]) -> np.ndarray:
        return _fuse_n([embs[n] for n in self._names],
                       [self._states[n].weight for n in self._names])

    def compute_fused_embedding(
        self,
        *args: np.ndarray,
        zero_modalities: tuple[str, ...] | list[str] | None = None,
        **kwargs: np.ndarray,
    ) -> np.ndarray:
        """Raw per-modality features -> single fused embedding.

        Accepts a positional 2-modal call
        ``compute_fused_embedding(ks_features, accel_features)``, a
        ``{modality_name: features}`` mapping, or name=features kwargs.

        ``zero_modalities`` (optional) names modalities whose block is replaced
        by a zero vector IN PLACE (the fused layout keeps all N ordered blocks;
        the named block becomes 0) instead of running its ONNX encoder. This
        builds a fused vector living in a lower-dimensional subspace without
        changing the fixed fused dimension, so the same CKKS matcher can compare
        it (e.g. the touch-zeroed 3-modal fallback: ``zero_modalities=['touch']``
        keeps the 512-d layout with the 128-d touch block == 0). Features for a
        zeroed modality are NOT required. The zero block is sized from a sibling
        (non-zeroed) embedding, which assumes every modality embeds at the same
        width (true for this deploy: fused_dim = embedding_dim * N). Zeroing must
        be applied symmetrically on template and probe for the distance to equal
        the reduced-modality distance (the zeroed slots contribute (0-0)^2 = 0).
        """
        if len(args) == 1 and not kwargs and isinstance(args[0], dict):
            feats: dict[str, np.ndarray] = args[0]
        elif kwargs and not args:
            feats = kwargs
        elif len(args) == 2 and not kwargs:  # legacy (ks, accel)
            feats = {"keystroke": args[0], "accel": args[1]}
        else:
            raise TypeError(
                "call as (ks, accel), ({name: features}), or name=features kwargs"
            )
        zero_set = set(zero_modalities or ())
        unknown = [n for n in zero_set if n not in self._states]
        if unknown:
            raise ValueError(
                f"zero_modalities not configured on this engine: {unknown}"
            )
        # Non-zeroed modalities must have features; zeroed ones need none.
        required = [n for n in self._names if n not in zero_set]
        missing = [n for n in required if n not in feats]
        if missing:
            raise ValueError(f"missing features for modalities: {missing}")
        embs: dict[str, np.ndarray] = {
            n: _embed_onnx(feats[n], self._states[n]) for n in required
        }
        if zero_set:
            if not embs:
                raise ValueError(
                    "cannot zero every modality: at least one modality must "
                    "provide features to size the zero block"
                )
            width = int(next(iter(embs.values())).shape[0])
            zero_block = np.zeros(width, dtype=np.float32)
            for n in zero_set:
                embs[n] = zero_block
        # _fuse orders by self._names, so the zeroed block stays in position and
        # the L2 renorm happens AFTER zeroing (equal-weight touch-zeroed == the
        # drop_touch geometry, since the common weight cancels in renorm).
        return self._fuse(embs)
