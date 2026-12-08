"""Mobile biometric engine: N-modal concat-fusion (keystroke + accel [+ touch + gyro]).

This host engine runs OUTSIDE the SGX enclave, so FR-4 (template
encryption) and NFR-6 (template-never-plaintext) are NOT satisfied when it
is used directly. The deployed configuration routes the mobile path through
the enclave worker instead (``src/fhe_remote/enclave_backed.py``); this
engine is the plaintext reference and the no-SGX fallback.

Fusion follows the BB-MAS tablet sweep (``scripts/bbmas_tablet_4modal_eer.py``,
``_concat_normalised`` + ``_fusion_eer``): weight each per-modality unit
embedding, concatenate the weighted embeddings, renormalise the
concatenation, then take a SINGLE L2 distance between the fused template
and the fused probe:

    fused = normalize(concat(w_1 * e_1, ..., w_k * e_k))
    score = L2(fused_template, fused_probe)

The engine is configured by an ORDERED list of modalities, each with its
own encoder + scaler + fusion weight. The historical 2-modal deployment is
the special case [keystroke(0.7), accel(0.3)] with threshold 0.358968 (the
``top2_keystroke0.70_accel`` EER operating point,
docs/eval/bbmas_tablet_4modal_eer.json). Weights and threshold are
data/config, not baked into the code, so a modality can be added, dropped,
or down-weighted without a code change.

Backwards compatibility: the old 2-modal constructor kwargs
(``keystroke_ckpt=..., accel_ckpt=...``) and the positional
``enroll(user, ks_features, accel_features)`` / ``authenticate(...)`` calls
still work unchanged; ``enroll``/``authenticate`` also accept a
``{modality_name: features}`` dict for the N-modal path.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

import joblib
import numpy as np
import torch
import yaml

from src.data.feature_engineer import transform_sessions
from src.data.window_sampler import make_windows
from src.model.transformer_encoder import TransformerBiEncoder

# Historical 2-modal concat-fusion weights + EER operating point.
_KEYSTROKE_WEIGHT = 0.7
_ACCEL_WEIGHT = 0.3
_DEFAULT_THRESHOLD = 0.358968171773016

# Default per-modality config paths (used when a spec omits an explicit one).
_DEFAULT_CONFIGS: dict[str, Path] = {
    "keystroke": Path("configs/bbmas_tablet_keystroke.yaml"),
    "touch": Path("configs/bbmas_tablet_touch.yaml"),
    "accel": Path("configs/bbmas_tablet_accel.yaml"),
    "gyro": Path("configs/bbmas_tablet_gyro.yaml"),
}


def _renorm(v: np.ndarray) -> np.ndarray:
    """L2-normalise to the unit sphere; pass a near-zero vector through."""
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return v.astype(np.float32)
    return (v / norm).astype(np.float32)


def _fuse_n(embs: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Weight -> concatenate -> renormalise. The N-modal generalisation of the
    sweep's ``_concat_normalised``. For [ks, accel] with [0.7, 0.3] this is
    byte-identical to the historical 2-modal fusion."""
    v = np.concatenate([w * e for w, e in zip(weights, embs)])
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return v.astype(np.float32)
    return (v / norm).astype(np.float32)


def _fuse(ks_emb: np.ndarray, accel_emb: np.ndarray) -> np.ndarray:
    """Historical 2-modal fusion, kept for parity checks and callers."""
    return _fuse_n([ks_emb, accel_emb], [_KEYSTROKE_WEIGHT, _ACCEL_WEIGHT])


@dataclass
class _ModalityState:
    """All the per-modality knobs needed to embed and scale a session."""
    model: TransformerBiEncoder
    scaler: Any  # sklearn MinMaxScaler
    passthrough_columns: tuple[int, ...]
    sequence_length: int
    stride: int
    pad_remainder: bool
    num_features: int


@dataclass
class ModalitySpec:
    """One modality's deployment artifacts + fusion weight (ordered in fusion)."""
    name: str
    ckpt: Path
    scaler: Path
    weight: float
    config: Path | None = None


@dataclass
class _MobileTemplate:
    # Verdict template: running mean of per-session fused vectors, renormalised.
    fused: np.ndarray
    # Per-modality running means (renormalised), keyed by modality name.
    # Diagnostic only; NOT the verdict.
    per_modality: dict[str, np.ndarray]
    n_enrol_samples: int


def _load_modality(
    cfg_path: Path,
    ckpt_path: Path,
    scaler_path: Path,
    device: str,
) -> _ModalityState:
    """Hydrate one TransformerBiEncoder + scaler from disk."""
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    model = TransformerBiEncoder(
        num_features=cfg["data"]["num_features"],
        d_model=cfg["model"]["d_model"],
        n_heads=cfg["model"]["n_heads"],
        n_layers=cfg["model"]["n_layers"],
        d_ff=cfg["model"]["d_ff"],
        dropout=cfg["model"]["dropout"],
        embedding_dim=cfg["model"]["embedding_dim"],
        key_vocab_size=cfg["model"].get("key_vocab_size", 0),
    ).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    bundle = joblib.load(scaler_path)
    if not isinstance(bundle, dict):
        # Legacy scaler.pkl saved as a bare MinMaxScaler (no metadata). Wrap it
        # and take every windowing knob from the modality config instead.
        bundle = {"scaler": bundle}
    default_passthrough = (
        (cfg["data"]["num_features"] - 1,)
        if cfg["data"].get("use_key_embedding", False) else ()
    )
    return _ModalityState(
        model=model,
        scaler=bundle["scaler"],
        passthrough_columns=tuple(bundle.get("passthrough_columns", default_passthrough)),
        sequence_length=int(bundle.get("sequence_length", cfg["data"]["sequence_length"])),
        stride=int(bundle.get("stride", cfg["data"].get("bbmas_window_stride", 16))),
        pad_remainder=bool(bundle.get("pad_remainder", cfg["data"].get("bbmas_pad_remainder", True))),
        num_features=int(bundle.get("num_features", cfg["data"]["num_features"])),
    )


def _embed(features: np.ndarray, state: _ModalityState, device: str) -> np.ndarray:
    """Window-pad -> scale -> forward -> mean-pool to a single L2-normalised vector."""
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
    x = torch.from_numpy(np.stack(scaled, axis=0)).to(device)
    with torch.no_grad():
        embs = state.model(x).cpu().numpy()
    pooled = embs.mean(axis=0)
    norm = float(np.linalg.norm(pooled))
    if norm < 1e-12:
        return pooled
    return (pooled / norm).astype(np.float32)


class MobileBiometricEngine:
    """N-modal concat-fusion engine for the BB-MAS tablet mobile flow.

    Configured with an ordered list of ``ModalitySpec``; the verdict is a
    single L2 distance between the fused template and the fused probe against
    a configurable threshold. Per-modality distances/weights in the response
    are diagnostic only. See the module docstring for the fusion definition
    and the backwards-compatible 2-modal API.
    """

    KEYSTROKE_CONFIG = _DEFAULT_CONFIGS["keystroke"]
    ACCEL_CONFIG = _DEFAULT_CONFIGS["accel"]

    def __init__(
        self,
        modalities: list[ModalitySpec] | None = None,
        *,
        keystroke_ckpt: Path | None = None,
        accel_ckpt: Path | None = None,
        keystroke_scaler: Path | None = None,
        accel_scaler: Path | None = None,
        device: str = "cpu",
        threshold: float = _DEFAULT_THRESHOLD,
        keystroke_config: Path | None = None,
        accel_config: Path | None = None,
    ) -> None:
        # Legacy 2-modal construction path (kwargs) -> build the spec list.
        if modalities is None:
            if keystroke_ckpt is None or accel_ckpt is None:
                raise ValueError("provide either `modalities` or the 2-modal kwargs")
            modalities = [
                ModalitySpec(
                    "keystroke", Path(keystroke_ckpt), Path(keystroke_scaler),
                    _KEYSTROKE_WEIGHT, keystroke_config or self.KEYSTROKE_CONFIG,
                ),
                ModalitySpec(
                    "accel", Path(accel_ckpt), Path(accel_scaler),
                    _ACCEL_WEIGHT, accel_config or self.ACCEL_CONFIG,
                ),
            ]
        if not modalities:
            raise ValueError("at least one modality is required")

        self._device = device
        self._threshold = float(threshold)
        self._names: list[str] = []
        self._states: dict[str, _ModalityState] = {}
        self._weights: dict[str, float] = {}
        for spec in modalities:
            for label, p in (("ckpt", spec.ckpt), ("scaler", spec.scaler)):
                if not Path(p).is_file():
                    raise FileNotFoundError(f"{spec.name} {label} missing: {p}")
            cfg = spec.config or _DEFAULT_CONFIGS.get(spec.name)
            if cfg is None:
                raise ValueError(f"no config for modality {spec.name!r}")
            self._names.append(spec.name)
            self._states[spec.name] = _load_modality(
                Path(cfg), Path(spec.ckpt), Path(spec.scaler), device,
            )
            self._weights[spec.name] = float(spec.weight)

        self._templates: dict[str, _MobileTemplate] = {}
        self._lock = RLock()

    @classmethod
    def from_mobile_config(
        cls, mobile_cfg: dict, *, ckpt_root: Path = Path("models"),
        device: str = "cpu", threshold: float = _DEFAULT_THRESHOLD,
    ) -> "MobileBiometricEngine":
        """Build from a deploy.yaml ``enclave.mobile`` block.

        Preferred form is an ordered ``modalities`` list (name/run/weight);
        the legacy keystroke_onnx/accel_onnx form maps to the 2-modal
        [keystroke(0.7), accel(0.3)] spec so existing configs keep working.
        """
        specs: list[ModalitySpec] = []
        if "modalities" in mobile_cfg:
            root = Path(mobile_cfg.get("ckpt_root", ckpt_root))
            for m in mobile_cfg["modalities"]:
                run = root / m["run"]
                specs.append(ModalitySpec(
                    name=m["name"],
                    ckpt=Path(m.get("ckpt", run / "best_model.pt")),
                    scaler=Path(m.get("scaler", run / "scaler.pkl")),
                    weight=float(m["weight"]),
                    config=Path(m["config"]) if m.get("config") else None,
                ))
        else:  # legacy 2-modal
            specs = [
                ModalitySpec(
                    "keystroke",
                    Path("models/bbmas_tablet_keystroke_s0/best_model.pt"),
                    Path(mobile_cfg["keystroke_scaler"]),
                    _KEYSTROKE_WEIGHT,
                ),
                ModalitySpec(
                    "accel",
                    Path("models/bbmas_tablet_accel_s0/best_model.pt"),
                    Path(mobile_cfg["accel_scaler"]),
                    _ACCEL_WEIGHT,
                ),
            ]
        return cls(specs, device=device, threshold=threshold)

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def device(self) -> str:
        return self._device

    @property
    def modalities(self) -> list[str]:
        return list(self._names)

    @property
    def weights(self) -> dict[str, float]:
        return dict(self._weights)

    @property
    def fused_dim(self) -> int:
        return sum(int(getattr(s.model, "embedding_dim", 128)) for s in self._states.values())

    @property
    def keystroke_weight(self) -> float:
        return self._weights.get("keystroke", _KEYSTROKE_WEIGHT)

    @property
    def accel_weight(self) -> float:
        return self._weights.get("accel", _ACCEL_WEIGHT)

    def is_enrolled(self, user_id: str) -> bool:
        with self._lock:
            return user_id in self._templates

    def enrolled_users(self) -> list[str]:
        with self._lock:
            return sorted(self._templates.keys())

    def reset(self) -> None:
        with self._lock:
            self._templates.clear()

    def forget(self, user_id: str) -> bool:
        with self._lock:
            return self._templates.pop(user_id, None) is not None

    def _normalize_features(
        self, features_or_ks: Any, accel_features: np.ndarray | None,
        zero_modalities: tuple[str, ...] | list[str] | None = None,
    ) -> dict[str, np.ndarray]:
        if isinstance(features_or_ks, dict):
            feats = features_or_ks
        else:  # positional 2-modal call: (ks_features, accel_features)
            if accel_features is None:
                raise TypeError(
                    "positional call needs (ks_features, accel_features); "
                    "for N-modal pass a {name: features} dict"
                )
            feats = {"keystroke": features_or_ks, "accel": accel_features}
        zero_set = set(zero_modalities or ())
        # Modalities named in zero_modalities are substituted with a zero block
        # (touch-zeroed 3-modal fallback), so their features are not required.
        missing = [n for n in self._names if n not in feats and n not in zero_set]
        if missing:
            raise ValueError(f"missing features for modalities: {missing}")
        return feats

    def _embed_all(self, feats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {n: _embed(feats[n], self._states[n], self._device) for n in self._names}

    def _fuse(self, embs: dict[str, np.ndarray]) -> np.ndarray:
        return _fuse_n([embs[n] for n in self._names],
                       [self._weights[n] for n in self._names])

    def _embed_and_fuse(
        self, feats: dict[str, np.ndarray],
        zero_modalities: tuple[str, ...] | list[str] | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Embed present modalities, substitute a zero block IN PLACE for any
        modality in ``zero_modalities`` (kept in fusion position), then
        concat-renorm fuse. Returns ``(fused_vector, per_modality_embeddings)``.

        Zeroed modalities are not embedded and need no features; the zero block
        is sized from a sibling embedding (every modality embeds at the same
        width in this deploy: fused_dim = embedding_dim * N). Mirrors
        ``FusedEnclaveEngine.compute_fused_embedding(zero_modalities=...)`` so the
        host fallback and the enclave path build the same touch-zeroed geometry.
        """
        zero_set = set(zero_modalities or ())
        unknown = [n for n in zero_set if n not in self._states]
        if unknown:
            raise ValueError(f"zero_modalities not configured: {unknown}")
        required = [n for n in self._names if n not in zero_set]
        missing = [n for n in required if n not in feats]
        if missing:
            raise ValueError(f"missing features for modalities: {missing}")
        embs = {n: _embed(feats[n], self._states[n], self._device) for n in required}
        if zero_set:
            if not embs:
                raise ValueError("cannot zero every modality")
            width = int(next(iter(embs.values())).shape[0])
            zblock = np.zeros(width, dtype=np.float32)
            for n in zero_set:
                embs[n] = zblock
        return self._fuse(embs), embs

    def enroll(
        self,
        user_id: str,
        features_or_ks: Any,
        accel_features: np.ndarray | None = None,
        *,
        zero_modalities: tuple[str, ...] | list[str] | None = None,
    ) -> dict[str, Any]:
        """Fold one session into the running-mean fused enrolment template.

        ``zero_modalities`` builds a touch-zeroed template (the named modality's
        block is 0) for the passive/continuous 3-modal fallback; it must match
        the ``zero_modalities`` used at authenticate for the distance to hold.
        """
        feats = self._normalize_features(features_or_ks, accel_features, zero_modalities)
        fused, embs = self._embed_and_fuse(feats, zero_modalities)

        with self._lock:
            existing = self._templates.get(user_id)
            if existing is None:
                merged_fused = fused
                merged_mod = dict(embs)
                n_samples = 1
            else:
                n_samples = existing.n_enrol_samples + 1
                merged_fused = (
                    existing.fused * existing.n_enrol_samples + fused
                ) / n_samples
                merged_mod = {
                    n: (existing.per_modality[n] * existing.n_enrol_samples + embs[n])
                    / n_samples
                    for n in self._names
                }
            self._templates[user_id] = _MobileTemplate(
                fused=_renorm(merged_fused),
                per_modality={n: _renorm(v) for n, v in merged_mod.items()},
                n_enrol_samples=n_samples,
            )

        resp: dict[str, Any] = {
            "status": "enrolled",
            "user_id": user_id,
            "n_enrol_samples": n_samples,
            "fused_embedding_dim": int(fused.size),
            "modalities": list(self._names),
            "embedding_dims": {n: int(embs[n].size) for n in self._names},
        }
        if "keystroke" in embs:
            resp["ks_embedding_dim"] = int(embs["keystroke"].size)
        if "accel" in embs:
            resp["accel_embedding_dim"] = int(embs["accel"].size)
        return resp

    def authenticate(
        self,
        user_id: str,
        features_or_ks: Any,
        accel_features: np.ndarray | None = None,
        *,
        zero_modalities: tuple[str, ...] | list[str] | None = None,
    ) -> dict[str, Any]:
        """Concat-fusion verdict: single L2 between fused template and probe.

        ``zero_modalities`` builds a touch-zeroed probe for the 3-modal fallback;
        it must match the template's ``zero_modalities`` (both sides zero the same
        block, so the zeroed slots contribute (0-0)^2 = 0 to the distance).
        """
        with self._lock:
            template = self._templates.get(user_id)
        if template is None:
            raise KeyError(f"user {user_id!r} not enrolled on mobile engine")

        feats = self._normalize_features(features_or_ks, accel_features, zero_modalities)
        fused_probe, embs = self._embed_and_fuse(feats, zero_modalities)

        score = float(np.linalg.norm(template.fused - fused_probe))
        per_mod_dist = {
            n: float(np.linalg.norm(template.per_modality[n] - embs[n]))
            for n in self._names
        }
        verdict = bool(score <= self._threshold)
        resp: dict[str, Any] = {
            "verdict": verdict,
            "score": float(score),
            "threshold": float(self._threshold),
            "user_id": user_id,
            "modalities": list(self._names),
            "distances": per_mod_dist,
            "weights": dict(self._weights),
        }
        if "keystroke" in per_mod_dist:
            resp["ks_distance"] = per_mod_dist["keystroke"]
            resp["ks_weight"] = self._weights["keystroke"]
        if "accel" in per_mod_dist:
            resp["accel_distance"] = per_mod_dist["accel"]
            resp["accel_weight"] = self._weights["accel"]
        return resp
