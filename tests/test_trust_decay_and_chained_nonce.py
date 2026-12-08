"""Unit tests for FR-7 chained nonce and FR-8 trust decay + lockout.

Exercises the helper functions directly (no FastAPI client) so the
tests don't drag in CKKS / ONNX / enclave dependencies.
"""
from __future__ import annotations

import time

import pytest


def _reset_module_state():
    """Wipe per-module dicts between tests."""
    from src.server import app as srv

    srv._challenges.clear()
    srv._CHAIN_HEAD.clear()
    srv._trust.clear()


# ----- FR-7 chained nonce -----


def test_chained_nonce_first_call_seeds_chain():
    from src.server import app as srv
    _reset_module_state()

    n0 = srv._issue_chained_challenge("alice", prev_nonce_hex=None, prev_verdict=False)
    assert len(n0) == 64
    assert srv._CHAIN_HEAD["alice"] == n0
    assert n0 in srv._challenges


def test_chained_nonce_derives_next_from_prev():
    from src.server import app as srv
    _reset_module_state()

    n0 = srv._issue_chained_challenge("alice", None, False)
    n1 = srv._issue_chained_challenge("alice", n0, True)
    # n1 must equal HMAC(seed, n0 || 0x01 || 'alice')[:32].hex()
    expected = srv._derive_next_nonce("alice", n0, True)
    assert n1 == expected
    assert srv._CHAIN_HEAD["alice"] == n1


def test_chained_nonce_detects_stale_chain():
    from src.server import app as srv
    _reset_module_state()

    n0 = srv._issue_chained_challenge("alice", None, False)
    # Advance the head past n0.
    n1 = srv._issue_chained_challenge("alice", n0, True)
    # Client tries to advance from the OLD head -> server resets.
    n_reset = srv._issue_chained_challenge("alice", n0, True)
    # Reset means we got a fresh random nonce, NOT the HMAC-derived
    # one (which would equal n1).
    assert n_reset != n1
    # And the head is now n_reset, not n1.
    assert srv._CHAIN_HEAD["alice"] == n_reset


def test_chained_nonce_is_deterministic_within_chain():
    from src.server import app as srv
    _reset_module_state()

    n0 = srv._issue_chained_challenge("alice", None, False)
    expected_n1 = srv._derive_next_nonce("alice", n0, False)
    n1 = srv._issue_chained_challenge("alice", n0, False)
    assert n1 == expected_n1


def test_chained_nonce_per_user_isolation():
    from src.server import app as srv
    _reset_module_state()

    a0 = srv._issue_chained_challenge("alice", None, False)
    b0 = srv._issue_chained_challenge("bob", None, False)
    assert a0 != b0
    assert srv._CHAIN_HEAD["alice"] == a0
    assert srv._CHAIN_HEAD["bob"] == b0


# ----- FR-8 trust decay + lockout -----


def test_trust_initial_state():
    from src.server import app as srv
    _reset_module_state()

    s = srv._get_trust("alice")
    assert s.trust_score == srv.TRUST_INITIAL
    assert s.fail_streak == 0
    assert s.locked_until == 0.0


def test_harness_policy_matches_server_fr8():
    """The offline time-to-detect harness must mirror the server FR-8 policy.

    scripts/loop_time_to_detect.py re-implements the trust/lockout state
    machine for its offline 'policy' mode. If its constants or update rule
    drift from src/server/app.py, the harness predicts a time-to-detect the
    deployed server does not enforce. This pins both to lock on the same
    consecutive-impostor cycle.
    """
    from src.server import app as srv
    from scripts.loop_time_to_detect import TrustPolicy

    _reset_module_state()
    policy = TrustPolicy()
    server_lock_cycle: int | None = None
    harness_lock_cycle: int | None = None
    for cycle in range(1, 11):
        srv._update_trust("zoe", passed=False)
        policy.update(passed=False)
        if server_lock_cycle is None and srv._is_locked("zoe")[0]:
            server_lock_cycle = cycle
        if harness_lock_cycle is None and policy.locked:
            harness_lock_cycle = cycle
    assert server_lock_cycle == srv.TRUST_FAIL_STREAK_LOCK
    assert harness_lock_cycle == server_lock_cycle


def test_trust_pass_reinforces_score_and_resets_streak():
    from src.server import app as srv
    _reset_module_state()

    s = srv._get_trust("alice")
    s.trust_score = 0.5
    s.fail_streak = 3
    out = srv._update_trust("alice", passed=True)
    assert out.trust_score > 0.5  # EMA toward 1.0
    assert out.fail_streak == 0


def test_trust_fail_drops_score_and_grows_streak():
    from src.server import app as srv
    _reset_module_state()

    s0 = srv._get_trust("alice")
    initial = s0.trust_score
    s = srv._update_trust("alice", passed=False)
    assert s.trust_score < initial
    assert s.fail_streak == 1


def test_trust_lockout_on_five_consecutive_fails():
    from src.server import app as srv
    _reset_module_state()

    for _ in range(srv.TRUST_FAIL_STREAK_LOCK):
        srv._update_trust("alice", passed=False)
    locked, secs = srv._is_locked("alice")
    assert locked is True
    assert 0 < secs <= srv.TRUST_LOCK_DURATION_S


def test_trust_not_locked_before_five_consecutive_fails():
    """A clean impostor streak must NOT lock before the 5th rejection.

    The fail decay has to keep trust at or above ``TRUST_FLOOR`` through
    the first four consecutive rejections so that the documented streak
    limit (and the API contract that advertises "5 consecutive fails")
    is what governs the lockout, not the trust floor preempting it on
    the 2nd fail.
    """
    from src.server import app as srv
    _reset_module_state()

    s = srv._get_trust("alice")
    for i in range(srv.TRUST_FAIL_STREAK_LOCK - 1):  # four fails
        s = srv._update_trust("alice", passed=False)
        locked, _ = srv._is_locked("alice")
        assert locked is False, (
            f"locked after only {i + 1} consecutive fails "
            f"(< {srv.TRUST_FAIL_STREAK_LOCK})"
        )
        assert s.trust_score >= srv.TRUST_FLOOR, (
            f"trust {s.trust_score:.3f} fell below floor {srv.TRUST_FLOOR} "
            f"after {i + 1} fails; the floor is preempting the streak branch"
        )
    assert s.fail_streak == srv.TRUST_FAIL_STREAK_LOCK - 1


def test_trust_locks_exactly_on_fifth_consecutive_fail():
    """The 5th consecutive rejection locks, governed by the streak branch."""
    from src.server import app as srv
    _reset_module_state()

    for _ in range(srv.TRUST_FAIL_STREAK_LOCK - 1):
        srv._update_trust("alice", passed=False)
    assert srv._is_locked("alice")[0] is False  # not yet
    s = srv._update_trust("alice", passed=False)  # the 5th fail
    assert s.fail_streak == srv.TRUST_FAIL_STREAK_LOCK
    locked, secs = srv._is_locked("alice")
    assert locked is True
    assert 0 < secs <= srv.TRUST_LOCK_DURATION_S


def test_trust_lockout_below_floor():
    from src.server import app as srv
    _reset_module_state()

    # The floor is the SECONDARY catch: a score that has already eroded to
    # just above the floor locks on the next fail, without a 5-streak.
    s = srv._get_trust("alice")
    s.trust_score = srv.TRUST_FLOOR + 0.01
    srv._update_trust("alice", passed=False)
    # After one fail from ~0.21: score := (1-α_fail)*score = 0.75*0.21 ~= 0.16,
    # below TRUST_FLOOR -> lockout via the floor branch (fail_streak is only 1).
    locked, _ = srv._is_locked("alice")
    assert locked is True


def test_trust_lockout_expires():
    from src.server import app as srv
    _reset_module_state()

    s = srv._get_trust("alice")
    s.locked_until = time.time() - 1.0  # already expired
    locked, _ = srv._is_locked("alice")
    assert locked is False


def test_trust_reset_via_endpoint_helper():
    from src.server import app as srv
    _reset_module_state()

    for _ in range(srv.TRUST_FAIL_STREAK_LOCK):
        srv._update_trust("alice", passed=False)
    # Simulate the /trust/{user_id}/reset endpoint.
    srv._trust.pop("alice", None)
    s = srv._get_trust("alice")
    assert s.trust_score == srv.TRUST_INITIAL
    assert s.fail_streak == 0
    assert s.locked_until == 0.0
