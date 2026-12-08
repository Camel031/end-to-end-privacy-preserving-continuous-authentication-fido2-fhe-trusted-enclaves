"""M5: relying-party fail-closed freshness against verdict suppression.

An untrusted host or active-network adversary can withhold or selectively
forward verdicts; the chained nonce only blocks replay/staleness of a verdict
that IS delivered, not suppression of one that is not. The relying party
therefore needs an independent freshness expectation: if no fresh verdict
arrives within a deadline, the session is treated as stale and fails closed,
so a hijacked session whose verdicts are suppressed is still revoked.
"""
from __future__ import annotations

import time


def _reset(srv) -> None:
    srv._trust.clear()


def test_never_authenticated_is_not_fresh():
    from src.server import app as srv
    _reset(srv)
    fresh, _age = srv._session_fresh("alice")
    assert fresh is False  # no verdict ever produced -> fail closed


def test_recent_verdict_is_fresh():
    from src.server import app as srv
    _reset(srv)
    srv._update_trust("alice", passed=True)
    fresh, age = srv._session_fresh("alice")
    assert fresh is True
    assert age < srv.TRUST_FRESHNESS_DEADLINE_S


def test_stale_verdict_fails_closed():
    from src.server import app as srv
    _reset(srv)
    s = srv._update_trust("alice", passed=True)
    # Backdate the last verdict beyond the freshness deadline.
    s.last_verdict_at = time.time() - (srv.TRUST_FRESHNESS_DEADLINE_S + 10.0)
    fresh, age = srv._session_fresh("alice")
    assert fresh is False
    assert age > srv.TRUST_FRESHNESS_DEADLINE_S


def test_update_trust_records_verdict_time():
    from src.server import app as srv
    _reset(srv)
    s = srv._update_trust("alice", passed=False)
    assert s.last_verdict_at > 0.0


def test_trust_status_exposes_freshness_gate():
    from src.server import app as srv
    _reset(srv)
    # Never authenticated: not fresh, and the combined gate denies.
    r = srv.trust_status("alice")
    assert r["fresh"] is False
    assert r["authorized"] is False
    assert r["seconds_since_verdict"] is None
    # After a passing verdict: fresh and authorized.
    srv._update_trust("alice", passed=True)
    r2 = srv.trust_status("alice")
    assert r2["fresh"] is True
    assert r2["authorized"] is True
    assert r2["policy"]["freshness_deadline_s"] == srv.TRUST_FRESHNESS_DEADLINE_S
