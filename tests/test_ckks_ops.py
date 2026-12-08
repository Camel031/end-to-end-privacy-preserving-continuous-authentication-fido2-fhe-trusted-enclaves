import numpy as np
import pytest


@pytest.fixture(scope="module")
def ckks_ctx():
    from src.fhe.ckks_context import create_ckks_context
    return create_ckks_context(poly_degree=16384, scale_bits=40, security_level=128)


def test_encrypted_euclidean_distance_squared(ckks_ctx):
    from src.fhe.ckks_ops import encrypted_distance_squared

    v1 = np.random.randn(128).astype(np.float64)
    v2 = np.random.randn(128).astype(np.float64)

    ct1 = ckks_ctx.encrypt(v1)
    ct2 = ckks_ctx.encrypt(v2)

    ct_dist = encrypted_distance_squared(ckks_ctx.crypto_context, ct1, ct2)

    decrypted = ckks_ctx.decrypt(ct_dist)
    expected = np.sum((v1 - v2) ** 2)

    assert abs(decrypted[0] - expected) < 0.01, (
        f"FHE dist^2={decrypted[0]:.6f}, expected={expected:.6f}"
    )


def test_encrypted_distance_zero_for_identical(ckks_ctx):
    from src.fhe.ckks_ops import encrypted_distance_squared

    v = np.random.randn(128).astype(np.float64)
    ct1 = ckks_ctx.encrypt(v)
    ct2 = ckks_ctx.encrypt(v)

    ct_dist = encrypted_distance_squared(ckks_ctx.crypto_context, ct1, ct2)
    decrypted = ckks_ctx.decrypt(ct_dist)

    assert abs(decrypted[0]) < 0.001


def test_distance_compresses_return_ciphertext(ckks_ctx):
    """the returned dist^2 ciphertext is mod-switched down to a
    single RNS limb, shrinking the return payload while preserving the
    decrypted value (we only ever read slot 0 after decrypt)."""
    from src.fhe.ckks_ops import encrypted_distance_squared
    from src.fhe.serialization import serialize_to_bytes

    v1 = np.random.randn(128).astype(np.float64)
    v2 = np.random.randn(128).astype(np.float64)
    ct1 = ckks_ctx.encrypt(v1)
    ct2 = ckks_ctx.encrypt(v2)
    expected = float(np.sum((v1 - v2) ** 2))

    ct_full = encrypted_distance_squared(
        ckks_ctx.crypto_context, ct1, ct2, compress_to=None
    )
    ct_small = encrypted_distance_squared(
        ckks_ctx.crypto_context, ct1, ct2, compress_to=1
    )

    assert abs(ckks_ctx.decrypt(ct_small)[0] - expected) < 0.01, "value not preserved"
    assert len(serialize_to_bytes(ct_small)) < len(serialize_to_bytes(ct_full)), (
        "compressed ciphertext should be smaller"
    )


def test_encrypted_distance_symmetric(ckks_ctx):
    from src.fhe.ckks_ops import encrypted_distance_squared

    v1 = np.random.randn(128).astype(np.float64)
    v2 = np.random.randn(128).astype(np.float64)

    ct1 = ckks_ctx.encrypt(v1)
    ct2 = ckks_ctx.encrypt(v2)

    dist_12 = ckks_ctx.decrypt(
        encrypted_distance_squared(ckks_ctx.crypto_context, ct1, ct2)
    )[0]
    dist_21 = ckks_ctx.decrypt(
        encrypted_distance_squared(ckks_ctx.crypto_context, ct2, ct1)
    )[0]

    assert abs(dist_12 - dist_21) < 0.01
