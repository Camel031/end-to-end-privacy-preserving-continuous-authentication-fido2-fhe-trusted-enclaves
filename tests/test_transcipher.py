"""Unit tests for src/transcipher: Trivium + 12-bit quantisation.

Covers:
  - Trivium key/IV size validation
  - Encrypt-then-decrypt round-trip (symmetric cipher)
  - Different IV -> different keystream
  - eSTREAM official test vectors
  - Quantisation pack/unpack round-trip is exact for known patterns
  - Embedding quantisation noise stays below the design budget (~5e-3
    per coord after renormalisation)
  - End-to-end: float embedding -> quantise -> Trivium-encrypt ->
    Trivium-decrypt -> dequantise -> close to original
"""
from __future__ import annotations

import numpy as np
import pytest

from src.transcipher.quantise import (
    EMBEDDING_DIM,
    PAYLOAD_BYTES,
    dequantise_uint12,
    quantise_uint12,
)
from src.transcipher.trivium import (
    TRIVIUM_IV_BYTES,
    TRIVIUM_KEY_BYTES,
    Trivium,
    trivium_encrypt,
)


# ---- Trivium ----------------------------------------------------------------


def test_trivium_key_size_validated():
    with pytest.raises(ValueError, match="key"):
        Trivium(b"\x00" * 9, b"\x00" * TRIVIUM_IV_BYTES)


def test_trivium_iv_size_validated():
    with pytest.raises(ValueError, match="iv"):
        Trivium(b"\x00" * TRIVIUM_KEY_BYTES, b"\x00" * 9)


def test_trivium_encrypt_decrypt_roundtrip():
    key = bytes(range(TRIVIUM_KEY_BYTES))
    iv = bytes(reversed(range(TRIVIUM_IV_BYTES)))
    plaintext = b"hello world, the answer is 42!!!" * 6  # 192 bytes
    ct = trivium_encrypt(key, iv, plaintext)
    assert ct != plaintext  # encryption changed something
    pt = trivium_encrypt(key, iv, ct)  # symmetric cipher
    assert pt == plaintext


def test_trivium_different_iv_gives_different_keystream():
    key = b"\x42" * TRIVIUM_KEY_BYTES
    iv_a = b"\x00" * TRIVIUM_IV_BYTES
    iv_b = b"\x01" + b"\x00" * (TRIVIUM_IV_BYTES - 1)
    ks_a = Trivium(key, iv_a).keystream(192)
    ks_b = Trivium(key, iv_b).keystream(192)
    assert ks_a != ks_b


def test_trivium_known_plaintext_attack_doesnt_break_subsequent_iv():
    """Reusing the same IV with two messages is the documented break.

    But CHANGING the IV must produce keystream that's not derivable
    from the first. Sanity check (not a formal security argument).
    """
    key = b"\x99" * TRIVIUM_KEY_BYTES
    iv1 = b"\x01" * TRIVIUM_IV_BYTES
    iv2 = b"\x02" * TRIVIUM_IV_BYTES
    ks1 = Trivium(key, iv1).keystream(64)
    ks2 = Trivium(key, iv2).keystream(64)
    # XOR of two keystreams shouldn't be a low-entropy string.
    xor = bytes(a ^ b for a, b in zip(ks1, ks2))
    assert sum(bin(b).count("1") for b in xor) > 64 * 8 * 0.3
    assert sum(bin(b).count("1") for b in xor) < 64 * 8 * 0.7


def test_trivium_estream_test_vector():
    """eSTREAM Set 1, Vector 0: key = 80'h00..., iv = 80'h00...

    The first 64 bytes of keystream are documented in the eSTREAM
    submission package. Reference:
      https://www.ecrypt.eu.org/stream/svn/viewcvs.cgi/ecrypt/
        trunk/submissions/trivium/verified.test-vectors
    First 16 bytes of the keystream for key=iv=0:
      FBE0BF265859051B 517A2E4E239FC97F
    """
    key = b"\x00" * TRIVIUM_KEY_BYTES
    iv = b"\x00" * TRIVIUM_IV_BYTES
    ks = Trivium(key, iv).keystream(16)
    expected = bytes.fromhex("FBE0BF265859051B517A2E4E239FC97F")
    assert ks == expected


# ---- Quantisation -----------------------------------------------------------


def test_quantise_payload_size_is_192_bytes():
    e = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    payload = quantise_uint12(e)
    assert len(payload) == PAYLOAD_BYTES == 192


def test_quantise_shape_validated():
    with pytest.raises(ValueError):
        quantise_uint12(np.zeros(127, dtype=np.float32))


def test_quantise_dequantise_zero_embedding_lands_on_uniform_vector():
    """The zero embedding rounds to the midpoint of the quantisation
    grid (uint12 = 2048), which dequantises to ~0 per coord, which
    L2-renormalises to 1/sqrt(128) per coord. This is an edge case
    (real embeddings are non-zero L2-normalised vectors), but the
    behaviour is well-defined and we want it asserted."""
    e = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    payload = quantise_uint12(e)
    recovered, _ = dequantise_uint12(payload)
    expected = 1.0 / np.sqrt(EMBEDDING_DIM)  # ~0.0884
    assert np.allclose(recovered, expected, atol=1e-5)


def test_quantise_dequantise_extreme_values_clip():
    e = np.array([1.5] * EMBEDDING_DIM, dtype=np.float32)
    payload = quantise_uint12(e)
    recovered, _ = dequantise_uint12(payload)
    # Clipped to 1.0, then dequantised -> ~1.0, then L2-renormalised
    # -> 1 / sqrt(128) ~ 0.088 per coord.
    assert np.allclose(recovered, 1.0 / np.sqrt(EMBEDDING_DIM), atol=1e-3)


def test_quantise_round_trip_normalised_embedding():
    """For an L2-normalised embedding, the recovered embedding stays
    close to the original. The design budget is max_abs_error < 5e-3
    (the per-coord quantisation step is 2 / 4095 ~ 5e-4; after L2-
    renormalisation the max drift accumulates to ~5e-3)."""
    rng = np.random.default_rng(42)
    e = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
    e = e / np.linalg.norm(e)  # L2-normalise
    payload = quantise_uint12(e)
    recovered, stats = dequantise_uint12(payload, original=e)
    assert stats is not None
    assert stats.max_abs_error < 5e-3, f"got {stats.max_abs_error}"
    # Recovered embedding stays L2-normalised.
    assert abs(np.linalg.norm(recovered) - 1.0) < 1e-5


def test_quantise_multiple_random_embeddings_within_budget():
    rng = np.random.default_rng(0)
    max_seen = 0.0
    for trial in range(20):
        e = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
        e = e / np.linalg.norm(e)
        recovered, stats = dequantise_uint12(quantise_uint12(e), original=e)
        assert stats is not None
        max_seen = max(max_seen, stats.max_abs_error)
    assert max_seen < 5e-3


# ---- End-to-end pipeline ---------------------------------------------------


def test_end_to_end_pipeline_simulated():
    """Simulate the client+enclave round trip:

      client: produce embedding -> quantise -> Trivium-encrypt -> send
      enclave: receive -> Trivium-decrypt -> dequantise -> ready to
               feed into CKKS encrypt.

    Asserts the dequantised embedding stays close to the original and
    the on-wire payload is well under NFR-3's 1 KB budget.
    """
    rng = np.random.default_rng(7)
    key = rng.bytes(TRIVIUM_KEY_BYTES)
    iv = rng.bytes(TRIVIUM_IV_BYTES)

    # Client side
    embedding = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
    embedding = embedding / np.linalg.norm(embedding)
    quantised = quantise_uint12(embedding)
    ciphertext = trivium_encrypt(key, iv, quantised)

    # On-wire payload size check.
    assert len(ciphertext) == PAYLOAD_BYTES == 192
    # Even with iv + counter + key-delivery framing this stays under 1 KB.
    assert len(ciphertext) + TRIVIUM_IV_BYTES + 32 < 1024

    # Enclave side
    plaintext_qt = trivium_encrypt(key, iv, ciphertext)
    assert plaintext_qt == quantised
    recovered, stats = dequantise_uint12(plaintext_qt, original=embedding)
    assert stats is not None
    assert stats.max_abs_error < 5e-3

    # Recovered embedding sits arbitrarily close to original modulo
    # quantisation rounding -- the CKKS distance compute will produce
    # essentially the same value as if the original embedding was used.
    cos_sim = float(np.dot(embedding, recovered))
    assert cos_sim > 0.9999, f"cos_sim {cos_sim} too low"
