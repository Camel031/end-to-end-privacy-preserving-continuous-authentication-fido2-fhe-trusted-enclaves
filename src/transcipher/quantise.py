"""12-bit linear quantisation for the 128-dim L2-normalised embedding.

Choice rationale:
  - 128 floats in [-1, 1] -> 12 bits per coordinate gives 192 bytes
    total payload (128 * 12 / 8). At 12 bits per coordinate the
    quantisation noise has variance roughly (2 / 2^12)^2 / 12 ~ 2e-8
    per coord. Aggregated over 128 dimensions the variance of d^2 is
    ~ 256 / (3 * 4^12) ~ 5e-6, well below the typical genuine/imposter
    margin (~ 0.05) on the KMT joint test. Empirically expect EER
    drift < 0.1 absolute.
  - 192 bytes is well within NFR-3's 1 KB / cycle budget.

Packing layout: little-endian bit-stream. Coordinate i lives in bits
[12*i .. 12*i+12), little-endian within each 12-bit group. Easy to
implement identically in both Python (server / enclave side) and JS
(browser side).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


EMBEDDING_DIM = 128
BITS_PER_COORD = 12
PAYLOAD_BYTES = (EMBEDDING_DIM * BITS_PER_COORD) // 8  # 192

# Quantisation range. The embeddings are L2-normalised so each
# coordinate falls in [-1, 1] in practice (norm-1 vector with mass
# spread across 128 dims has max |x_i| ~ 1; only highly peaked
# embeddings exceed this and we clip them).
_RANGE_LO = -1.0
_RANGE_HI = 1.0


@dataclass(frozen=True)
class DequantisationStats:
    """Diagnostic stats from a dequantise pass."""

    clipped_lo: int  # number of coordinates clipped at _RANGE_LO
    clipped_hi: int  # number of coordinates clipped at _RANGE_HI
    max_abs_error: float  # max |original - dequantised| over recovered coords


def _pack_uint12(values: np.ndarray) -> bytes:
    """Pack 128 uint12 values (already in [0, 4095]) into 192 bytes."""
    if values.shape != (EMBEDDING_DIM,):
        raise ValueError(f"expected shape ({EMBEDDING_DIM},), got {values.shape}")
    out = bytearray(PAYLOAD_BYTES)
    for i, v in enumerate(values):
        v = int(v) & 0xFFF
        bit_off = i * BITS_PER_COORD
        byte_off = bit_off // 8
        shift = bit_off % 8
        # Up to two bytes are touched per 12-bit group.
        out[byte_off]     |= (v << shift) & 0xFF
        out[byte_off + 1] |= (v >> (8 - shift)) & 0xFF
        if shift > 4:  # the third byte gets the spill
            out[byte_off + 2] |= (v >> (16 - shift)) & 0xFF
    return bytes(out)


def _unpack_uint12(payload: bytes) -> np.ndarray:
    """Inverse of _pack_uint12. Returns shape (128,) of uint16 in [0, 4095]."""
    if len(payload) != PAYLOAD_BYTES:
        raise ValueError(f"payload must be {PAYLOAD_BYTES} bytes")
    out = np.zeros(EMBEDDING_DIM, dtype=np.uint16)
    for i in range(EMBEDDING_DIM):
        bit_off = i * BITS_PER_COORD
        byte_off = bit_off // 8
        shift = bit_off % 8
        v = payload[byte_off] >> shift
        v |= payload[byte_off + 1] << (8 - shift)
        if shift > 4:
            v |= payload[byte_off + 2] << (16 - shift)
        out[i] = v & 0xFFF
    return out


def quantise_uint12(embedding: np.ndarray) -> bytes:
    """Quantise a (128,) float embedding into 192 packed uint12 bytes.

    Coordinates outside [-1, 1] are clipped. Linear quantisation
    range [-1, 1] -> [0, 4095].
    """
    if embedding.shape != (EMBEDDING_DIM,):
        raise ValueError(f"expected shape ({EMBEDDING_DIM},), got {embedding.shape}")
    clipped = np.clip(embedding, _RANGE_LO, _RANGE_HI)
    scaled = (clipped - _RANGE_LO) / (_RANGE_HI - _RANGE_LO)  # [0, 1]
    quantised = np.round(scaled * 4095.0).astype(np.int32)
    quantised = np.clip(quantised, 0, 4095)
    return _pack_uint12(quantised)


def dequantise_uint12(
    payload: bytes,
    original: np.ndarray | None = None,
) -> tuple[np.ndarray, DequantisationStats | None]:
    """Inverse of quantise_uint12.

    Returns ``(embedding, stats)`` where stats is non-None when
    `original` is supplied (computes max |x_i - dequant(quant(x_i))|).
    The dequantised embedding is L2-renormalised so it matches the
    pre-quantisation expectation that ||x||_2 == 1 to within rounding.
    """
    raw = _unpack_uint12(payload).astype(np.float32)
    scaled = raw / 4095.0  # [0, 1]
    embedding = scaled * (_RANGE_HI - _RANGE_LO) + _RANGE_LO  # [-1, 1]

    # L2-renormalise -- preserves the cosine-distance behaviour the
    # downstream CKKS distance compute expects.
    n = float(np.linalg.norm(embedding))
    if n > 1e-12:
        embedding = embedding / n

    stats: DequantisationStats | None = None
    if original is not None:
        clipped_lo = int((original < _RANGE_LO).sum())
        clipped_hi = int((original > _RANGE_HI).sum())
        # Compare against re-normalised original for fair error.
        orig_n = float(np.linalg.norm(original))
        ref = (original / orig_n) if orig_n > 1e-12 else original
        max_err = float(np.max(np.abs(embedding - ref)))
        stats = DequantisationStats(
            clipped_lo=clipped_lo,
            clipped_hi=clipped_hi,
            max_abs_error=max_err,
        )
    return embedding, stats
