"""The masked judge must NOT return decrypted scalars to the host (distance-oracle defense)."""
import numpy as np

from src.enclave.worker import _handle_decrypt_and_judge_masked
from src.fhe.ckks_context import create_ckks_context
from src.fhe.serialization import serialize_to_bytes
from src.fido.credential import FidoCredential


def _masked_blob(ctx, dist_sq, threshold_sq, r_n):
    slot = ctx.crypto_context.GetRingDimension() // 2
    pad = [0.0] * (slot - 1)
    ct_dist = ctx.crypto_context.Encrypt(
        ctx.public_key,
        ctx.crypto_context.MakeCKKSPackedPlaintext([dist_sq + r_n, *pad]),
    )
    ct_thr = ctx.crypto_context.Encrypt(
        ctx.public_key,
        ctx.crypto_context.MakeCKKSPackedPlaintext([threshold_sq + r_n, *pad]),
    )
    db = serialize_to_bytes(ct_dist)
    tb = serialize_to_bytes(ct_thr)
    return db + tb, len(db)


def _make_cred():
    return FidoCredential.generate()


def test_masked_judge_returns_verdict_only():
    ctx = create_ckks_context(poly_degree=16384, scale_bits=40, security_level=128)
    cred = _make_cred()
    blob, dist_len = _masked_blob(ctx, dist_sq=0.05, threshold_sq=0.30, r_n=123.4)
    resp, sig = _handle_decrypt_and_judge_masked(
        {"ct_dist_len": dist_len}, blob, ctx, cred,
    )
    assert resp["status"] == "ok"
    assert resp["passed"] is True  # 0.05 < 0.30
    assert "masked_distance" not in resp
    assert "masked_threshold" not in resp
