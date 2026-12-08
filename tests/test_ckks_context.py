import pytest
import numpy as np


def test_create_ckks_context(config: dict):
    from src.fhe.ckks_context import create_ckks_context

    ctx = create_ckks_context(
        poly_degree=config["fhe"]["poly_degree"],
        scale_bits=config["fhe"]["scale_bits"],
        security_level=config["fhe"]["security_level"],
    )

    assert ctx is not None
    assert ctx.crypto_context is not None
    assert ctx.public_key is not None
    assert ctx.secret_key is not None


def test_encrypt_decrypt_roundtrip():
    from src.fhe.ckks_context import create_ckks_context

    ctx = create_ckks_context(poly_degree=16384, scale_bits=40, security_level=128)

    original = np.random.randn(128).astype(np.float64)
    ciphertext = ctx.encrypt(original)
    decrypted = ctx.decrypt(ciphertext)

    np.testing.assert_allclose(original, decrypted[:128], atol=1e-6)
