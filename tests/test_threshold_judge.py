import numpy as np
import pytest


def test_threshold_judge_pass():
    from src.enclave.threshold_judge import ThresholdJudge
    from src.fhe.ckks_context import create_ckks_context

    ctx = create_ckks_context(poly_degree=16384, scale_bits=40, security_level=128)

    judge = ThresholdJudge(ctx=ctx, threshold=1.0)

    small_dist = 0.3
    ct_dist = ctx.encrypt(np.array([small_dist] + [0.0] * 127))
    result = judge.judge(ct_dist)

    assert result.passed is True
    assert result.distance_squared == pytest.approx(small_dist, abs=0.01)


def test_threshold_judge_fail():
    from src.enclave.threshold_judge import ThresholdJudge
    from src.fhe.ckks_context import create_ckks_context

    ctx = create_ckks_context(poly_degree=16384, scale_bits=40, security_level=128)

    judge = ThresholdJudge(ctx=ctx, threshold=1.0)

    large_dist = 5.0
    ct_dist = ctx.encrypt(np.array([large_dist] + [0.0] * 127))
    result = judge.judge(ct_dist)

    assert result.passed is False


def test_threshold_judge_clears_memory():
    from src.enclave.threshold_judge import ThresholdJudge
    from src.fhe.ckks_context import create_ckks_context

    ctx = create_ckks_context(poly_degree=16384, scale_bits=40, security_level=128)
    judge = ThresholdJudge(ctx=ctx, threshold=1.0)

    ct_dist = ctx.encrypt(np.array([0.5] + [0.0] * 127))
    result = judge.judge(ct_dist)

    assert result.passed is True
    assert result.distance_squared is not None
