"""Enclave-side ONNX inference (encoder, no FHE here)."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
from sklearn.preprocessing import MinMaxScaler

from src.data.window_sampler import make_windows


class EnclaveEngine:
    """ONNX inference engine designed to run inside an SGX Enclave.

    Responsibilities (all within TEE trust boundary):
        1. Preprocess raw keystroke features (MinMaxScaler with optional
           passthrough columns for an integer key id used by the
           learnable key embedding).
        2. Window variable-length input into fixed-length sequences and
           run ONNX inference on each window.
        3. Return a single L2-normalized embedding (the auth path) or all
           per-window embeddings (the enrollment path).

    The class has no SGX-specific API calls -- isolation is provided by
    Gramine LibOS at runtime. For unit tests it can be constructed
    without a scaler bundle, in which case it falls back to fitting a
    MinMaxScaler on the first input (legacy behaviour; do not use in
    production).
    """

    def __init__(
        self,
        model_path: Path | str,
        embedding_dim: int = 128,
        scaler_bundle_path: Path | str | None = None,
        sequence_length: int | None = None,
    ) -> None:
        self.embedding_dim = embedding_dim
        self._session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )

        if scaler_bundle_path is not None:
            bundle = joblib.load(scaler_bundle_path)
            self._scaler: MinMaxScaler = bundle["scaler"]
            self._passthrough_columns: tuple[int, ...] = tuple(
                bundle.get("passthrough_columns", ())
            )
            self._scaler_fitted = True
            self._sequence_length = sequence_length or bundle.get("sequence_length")
            self._num_features = bundle.get("num_features")
        else:
            # Legacy / test path: dynamic fit on first preprocess call.
            self._scaler = MinMaxScaler(feature_range=(0, 1))
            self._passthrough_columns = ()
            self._scaler_fitted = False
            self._sequence_length = sequence_length
            self._num_features = None

    def preprocess(self, raw_features: np.ndarray) -> np.ndarray:
        """Apply MinMaxScaler to non-passthrough columns; copy passthrough.

        `raw_features` has shape (n_keystrokes, num_features). The
        returned array has the same shape and dtype float32, with
        non-passthrough columns scaled to [0, 1] using the pre-fit
        scaler and passthrough columns (e.g. an integer key id)
        copied through unchanged.
        """
        if not self._scaler_fitted:
            # Legacy dynamic fit -- emit a warning would be nice but
            # avoid pulling in the warnings module just for this path.
            self._scaler.fit(raw_features)
            self._scaler_fitted = True

        if not self._passthrough_columns:
            return self._scaler.transform(raw_features).astype(np.float32)

        n_cols = raw_features.shape[1]
        fit_cols = [c for c in range(n_cols) if c not in self._passthrough_columns]
        scaled_part = self._scaler.transform(raw_features[:, fit_cols])
        full = np.empty_like(raw_features, dtype=np.float32)
        for new_i, orig_i in enumerate(fit_cols):
            full[:, orig_i] = scaled_part[:, new_i]
        for c in self._passthrough_columns:
            full[:, c] = raw_features[:, c]
        return full

    def _windows_from_raw(self, raw_features: np.ndarray) -> list[np.ndarray]:
        """Slice `raw_features` into fixed-length pre-scaler windows.

        - If shorter than `sequence_length`, return one zero-padded window.
        - If equal, return one window.
        - If longer, slide with stride = sequence_length // 2 (50%
          overlap, matches the training-time stride/window ratio used by
          the Aalto pipeline at seq=16).
        """
        seq_len = self._sequence_length or raw_features.shape[0]
        n, num_features = raw_features.shape

        if n == seq_len:
            return [raw_features]
        if n < seq_len:
            window = np.zeros((seq_len, num_features), dtype=raw_features.dtype)
            window[:n] = raw_features
            return [window]
        stride = max(1, seq_len // 2)
        return make_windows(
            raw_features, window_size=seq_len, stride=stride, pad_remainder=True,
        )

    def _run_inference(self, batch: np.ndarray) -> np.ndarray:
        """Run ONNX session on a (B, seq_len, num_features) batch."""
        result = self._session.run(["encoded"], {"input": batch.astype(np.float32)})
        return result[0]

    def compute_embedding(self, raw_features: np.ndarray) -> np.ndarray:
        """Variable-length raw input -> single L2-normalized embedding.

        Multi-window inputs are aggregated by mean and re-normalized.
        Used by both `/authenticate` (live sample) and the simpler
        single-window enroll path.
        """
        windows = self._windows_from_raw(raw_features)
        batch = np.stack([self.preprocess(w) for w in windows], axis=0)
        embeddings = self._run_inference(batch)

        if len(windows) == 1:
            embedding = embeddings[0]
        else:
            mean_emb = embeddings.mean(axis=0)
            embedding = mean_emb

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding.astype(np.float32)

    def compute_window_embeddings(self, raw_features: np.ndarray) -> np.ndarray:
        """Variable-length raw input -> (n_windows, embedding_dim) array.

        Each row is the L2-normalized embedding of one window. Used by
        enrollment if a multi-template strategy is desired (the FHE
        server stores a mean for now, but this hook keeps the option
        open for Phase 2+).
        """
        windows = self._windows_from_raw(raw_features)
        batch = np.stack([self.preprocess(w) for w in windows], axis=0)
        embeddings = self._run_inference(batch)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        return (embeddings / norms).astype(np.float32)
