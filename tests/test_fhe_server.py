import numpy as np
import pytest


@pytest.fixture(scope="module")
def fhe_server():
    from src.fhe.fhe_server import FHEServer
    return FHEServer(poly_degree=16384, scale_bits=40, security_level=128)


def test_enroll_user(fhe_server):
    template = np.random.randn(128).astype(np.float64)
    fhe_server.enroll_user("user_001", template)
    assert "user_001" in fhe_server.templates


def test_compute_auth_distance(fhe_server):
    template = np.random.randn(128).astype(np.float64)
    fhe_server.enroll_user("user_002", template)

    live = template + np.random.randn(128) * 0.01
    ct_live = fhe_server.ctx.encrypt(live)

    ct_dist = fhe_server.compute_distance("user_002", ct_live)

    dist_val = fhe_server.ctx.decrypt(ct_dist)[0]
    expected = np.sum((template - live) ** 2)

    assert abs(dist_val - expected) < 0.1


def test_compute_auth_rejects_unknown_user(fhe_server):
    ct_live = fhe_server.ctx.encrypt(np.random.randn(128))
    with pytest.raises(KeyError):
        fhe_server.compute_distance("nonexistent_user", ct_live)


def test_compute_distance_respects_large_embedding_dim():
    """embedding_dim greater than the legacy hard-coded 128 must not
    truncate the rotation-sum.

    encrypted_distance_squared folds slots with shift = vector_dim // 2.
    With a stale vector_dim=128 default, only slots 0..127 are summed, so
    a 256-d distance silently drops the upper half. The server must pass
    its configured embedding_dim through to the distance op.
    """
    from src.fhe.fhe_server import FHEServer

    dim = 256
    server = FHEServer(
        poly_degree=16384, scale_bits=40, security_level=128, embedding_dim=dim
    )
    rng = np.random.default_rng(0)
    template = rng.standard_normal(dim).astype(np.float64)
    live = rng.standard_normal(dim).astype(np.float64)

    server.enroll_user("u256", template)
    ct_live = server.ctx.encrypt(live)
    got = server.ctx.decrypt(server.compute_distance("u256", ct_live))[0]
    expected = float(np.sum((live - template) ** 2))

    assert abs(got - expected) < 0.1, (
        f"FHE dist^2={got:.6f}, expected={expected:.6f} "
        f"(upper-half slots likely dropped)"
    )


def test_compute_distance_dim_beyond_rotation_floor():
    """Threading a configured embedding_dim into the rotation-sum must
    also provision the rotation keys it needs.

    The rotation-sum folds with shifts vector_dim//2, //4, ... 1. A dim
    of 512 needs an EvalRotate(256) key; the legacy keygen only made
    powers of two up to 128, so a >256 dim used to crash with
    'EvalKey ... not found'. The context must generate keys covering the
    configured dim.
    """
    from src.fhe.fhe_server import FHEServer

    dim = 512
    server = FHEServer(
        poly_degree=16384, scale_bits=40, security_level=128, embedding_dim=dim
    )
    rng = np.random.default_rng(2)
    template = rng.standard_normal(dim).astype(np.float64)
    live = rng.standard_normal(dim).astype(np.float64)

    server.enroll_user("u512", template)
    ct_live = server.ctx.encrypt(live)
    got = server.ctx.decrypt(server.compute_distance("u512", ct_live))[0]
    expected = float(np.sum((live - template) ** 2))

    assert abs(got - expected) < 0.2, f"FHE dist^2={got:.6f}, expected={expected:.6f}"
