import pytest

from src.server.confidence import match_confidence


def test_confidence_at_perfect_match_is_one():
    assert match_confidence(0.0, 0.30) == pytest.approx(1.0)


def test_confidence_at_threshold_is_half():
    assert match_confidence(0.30, 0.30) == pytest.approx(0.5)


def test_confidence_at_double_threshold_is_zero():
    assert match_confidence(0.60, 0.30) == pytest.approx(0.0)


def test_confidence_clamped_below_zero():
    assert match_confidence(5.0, 0.30) == 0.0


def test_confidence_clamped_above_one():
    assert match_confidence(-1.0, 0.30) == 1.0


def test_confidence_genuine_keystroke_point():
    # genuine Dist^2 ~ 0.08 against tau^2 = 0.30 -> ~0.867
    assert match_confidence(0.08, 0.30) == pytest.approx(0.8667, abs=1e-3)


def test_confidence_invalid_threshold_raises():
    with pytest.raises(ValueError):
        match_confidence(0.1, 0.0)
