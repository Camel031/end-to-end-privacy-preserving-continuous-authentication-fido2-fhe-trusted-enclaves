"""the secret key is routed to a separate sealed directory.

On the SGX deployment that directory is the Gramine MRSIGNER-encrypted
/sealed mount; here we verify the file routing and the load path. The
actual at-rest encryption is provided by Gramine on the SGX VM and is
not exercised by these tests (no enclave locally).
"""
from __future__ import annotations

import numpy as np
import openfhe
import pytest

_PARAMS = dict(poly_degree=16384, scale_bits=40, security_level=128)


@pytest.fixture(scope="module")
def ctx():
    from src.fhe.ckks_context import create_ckks_context

    return create_ckks_context(embedding_dim=128, **_PARAMS)


def test_sealed_dir_routes_only_secret_key(ctx, tmp_path):
    from src.fhe.key_store import save_keys

    keys_dir = tmp_path / "keys"
    sealed_dir = tmp_path / "sealed"
    save_keys(ctx, keys_dir, sealed_dir=sealed_dir, **_PARAMS)

    # The secret key lives in the sealed dir, nowhere else.
    assert (sealed_dir / "secret_key.bin").exists()
    assert not (keys_dir / "secret_key.bin").exists()
    # The non-sensitive material stays in keys_dir.
    for name in (
        "crypto_context.bin",
        "public_key.bin",
        "eval_mult.bin",
        "eval_rot.bin",
        "meta.json",
    ):
        assert (keys_dir / name).exists(), name
        assert not (sealed_dir / name).exists(), name


def test_default_keeps_secret_key_in_keys_dir(ctx, tmp_path):
    """Backward compatibility: no sealed_dir -> secret key in keys_dir."""
    from src.fhe.key_store import save_keys

    keys_dir = tmp_path / "keys"
    save_keys(ctx, keys_dir, **_PARAMS)
    assert (keys_dir / "secret_key.bin").exists()


def test_load_needs_sealed_dir_and_round_trips(ctx, tmp_path):
    from src.fhe.key_store import load_keys, save_keys

    keys_dir = tmp_path / "keys"
    sealed_dir = tmp_path / "sealed"
    fp = save_keys(ctx, keys_dir, sealed_dir=sealed_dir, **_PARAMS)

    expected = dict(
        expected_poly_degree=_PARAMS["poly_degree"],
        expected_scale_bits=_PARAMS["scale_bits"],
        expected_security_level=_PARAMS["security_level"],
    )

    # Without the sealed dir the secret key cannot be found -> no load.
    assert load_keys(keys_dir, **expected) is None

    # Encrypt under the live context, then reload from disk (clearing the
    # global eval-key registry first so the re-deserialize is clean) and
    # confirm the reloaded secret key decrypts it.
    v = np.random.default_rng(0).standard_normal(128)
    ct = ctx.encrypt(v)
    try:
        openfhe.ClearEvalMultKeys()
    except Exception:
        pass
    try:
        ctx.crypto_context.ClearEvalAutomorphismKeys()
    except Exception:
        pass

    loaded = load_keys(keys_dir, sealed_dir=sealed_dir, **expected)
    assert loaded is not None
    assert loaded.fingerprint == fp
    dec = loaded.ctx.decrypt(ct)[:5]
    assert np.allclose(dec, v[:5], atol=1e-3)
