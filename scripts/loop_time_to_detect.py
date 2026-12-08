"""Time-to-detect / cycles-to-lockout harness for the FR-8 trust policy.

Drives authentication cycles back to back against a simulated session
hijack: a run of genuine probes to establish trust, then a switch to an
impostor that the encoder rejects, and measures how many post-switch
cycles elapse before the server locks the account (HTTP 423) -- the
empirical cycles-to-lockout. Multiplied by the re-authentication interval,
that is the time to detect a hijacked session, which Section
\\ref{subsec:cost} of the paper names as the operative metric for a
background continuous-authentication monitor.

The trust / lockout policy is FR-8 in src/server/app.py:
    pass -> trust := (1 - a_pass) * trust + a_pass            ; streak := 0
    fail -> trust := (1 - a_fail) * trust                     ; streak += 1
    lock when streak >= FAIL_STREAK_LOCK or trust < TRUST_FLOOR
with the deployed constants
    a_pass = 0.3, a_fail = 0.25, FAIL_STREAK_LOCK = 5, TRUST_FLOOR = 0.2.
The fail branch multiplies trust by (1 - a_fail) = 0.75 each rejection, so
from a saturated trust ~1.0 a clean impostor streak stays at or above
TRUST_FLOOR through the 4th fail (0.75^4 ~= 0.32) and the 5-consecutive-fail
streak branch governs the lock on the 5th -- empirical cycles-to-lockout is 5
when every impostor probe is rejected. The trust floor is the secondary catch
for gradual erosion (mixed pass/fail that never forms a clean 5-streak);
--impostor-pass-prob lets you explore an imperfect rejector where occasional
passes reset the streak and let trust recover.

Two modes:

  live    -- drive the real deployed server. Genuine probes go to the
             stateful POST /authenticate so the FR-8 trust EMA actually
             advances; the harness reads GET /trust/{user_id} after each
             cycle and stops when the server reports locked=true (or a
             cycle returns HTTP 423). Requires an enrolled user and a
             genuine keystroke window (and, for the impostor phase, an
             impostor window, e.g. a second user's). Mutates server state:
             it calls POST /trust/{user_id}/reset at the start (and,
             unless --no-reset-after, at the end) to leave the account
             clean.

  policy  -- no server. Re-implements the FR-8 update locally and replays
             the same genuine-then-impostor schedule to predict
             cycles-to-lockout analytically. Use this to sanity-check the
             live run, sweep policy constants, or estimate time-to-detect
             before a deployment is available. This is the default so the
             script does nothing destructive unless --mode live is given.

Example (offline, predicts cycles-to-lockout from the deployed policy):
    python scripts/loop_time_to_detect.py --mode policy \\
        --genuine-cycles 10 --max-impostor-cycles 20 \\
        --reauth-interval-s 3.0

Example (live, against a deployment; needs two enrolled-ish windows):
    python scripts/loop_time_to_detect.py --mode live \\
        --url http://<host>:8000 --user-id demo_user \\
        --genuine-window genuine.json --impostor-window impostor.json \\
        --reauth-interval-s 3.0 --out docs/eval/m7_ttd_azure.json

This module never runs on import; call main() (or run as a script).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import httpx
except ImportError:  # pragma: no cover - httpx is a declared dependency
    httpx = None  # type: ignore[assignment]


# FR-8 deployed policy constants (mirrors src/server/app.py). Kept here so
# the 'policy' mode predicts exactly what the live server enforces; if the
# server constants change, update these -- the consistency test
# tests/test_trust_decay_and_chained_nonce.py::test_harness_policy_matches_server_fr8
# fails on drift. The fail update is a plain EMA toward 0 with no extra
# penalty, matching the server.
FR8_TRUST_INITIAL = 1.0
FR8_ALPHA_PASS = 0.3
FR8_ALPHA_FAIL = 0.25
FR8_FAIL_STREAK_LOCK = 5
FR8_TRUST_FLOOR = 0.2

DEFAULT_SEQUENCE_LENGTH = 32
DEFAULT_NUM_FEATURES = 5


@dataclass
class TrustPolicy:
    """Local re-implementation of the FR-8 trust/lockout state machine."""

    alpha_pass: float = FR8_ALPHA_PASS
    alpha_fail: float = FR8_ALPHA_FAIL
    fail_streak_lock: int = FR8_FAIL_STREAK_LOCK
    trust_floor: float = FR8_TRUST_FLOOR
    trust_score: float = FR8_TRUST_INITIAL
    fail_streak: int = 0
    locked: bool = False

    def update(self, passed: bool) -> None:
        """Apply one verdict. Sets self.locked when the policy trips."""
        if passed:
            self.trust_score = (
                (1.0 - self.alpha_pass) * self.trust_score + self.alpha_pass * 1.0
            )
            self.fail_streak = 0
        else:
            self.trust_score = (1.0 - self.alpha_fail) * self.trust_score
            self.fail_streak += 1
            if (
                self.fail_streak >= self.fail_streak_lock
                or self.trust_score < self.trust_floor
            ):
                self.locked = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "trust_score": round(self.trust_score, 6),
            "fail_streak": self.fail_streak,
            "locked": self.locked,
        }


@dataclass
class CycleRecord:
    """One authentication cycle in the loop."""

    index: int
    phase: str  # "genuine" or "impostor"
    passed: bool
    trust_score: float | None
    fail_streak: int | None
    locked: bool
    http_status: int | None = None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "index": self.index,
            "phase": self.phase,
            "passed": self.passed,
            "locked": self.locked,
        }
        if self.trust_score is not None:
            d["trust_score"] = round(self.trust_score, 6)
        if self.fail_streak is not None:
            d["fail_streak"] = self.fail_streak
        if self.http_status is not None:
            d["http_status"] = self.http_status
        if self.note is not None:
            d["note"] = self.note
        return d


@dataclass
class DetectionResult:
    """Outcome of one hijack run."""

    locked: bool
    genuine_cycles: int
    impostor_cycles_to_lock: int | None
    reauth_interval_s: float
    time_to_detect_s: float | None
    cycles: list[CycleRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "locked": self.locked,
            "genuine_cycles": self.genuine_cycles,
            "impostor_cycles_to_lock": self.impostor_cycles_to_lock,
            "reauth_interval_s": self.reauth_interval_s,
            "time_to_detect_s": (
                round(self.time_to_detect_s, 4)
                if self.time_to_detect_s is not None
                else None
            ),
            "cycles": [c.to_dict() for c in self.cycles],
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cycles-to-lockout / time-to-detect for the FR-8 trust policy.",
    )
    parser.add_argument(
        "--mode",
        choices=("policy", "live"),
        default="policy",
        help=(
            "'policy' (default) predicts cycles-to-lockout offline with no "
            "server. 'live' drives the deployed server and reads /trust."
        ),
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://127.0.0.1:8000",
        help="Base URL of the VM 1 trusted authenticator (live mode).",
    )
    parser.add_argument(
        "--user-id",
        type=str,
        default="demo_user",
        help="An already-enrolled user id (live mode).",
    )
    parser.add_argument(
        "--genuine-cycles",
        type=int,
        default=10,
        help="Number of genuine probes to build trust before the switch.",
    )
    parser.add_argument(
        "--max-impostor-cycles",
        type=int,
        default=20,
        help="Cap on post-switch impostor probes (stop earlier if locked).",
    )
    parser.add_argument(
        "--reauth-interval-s",
        type=float,
        default=3.0,
        help=(
            "Wall seconds between re-authentication cycles. Used to convert "
            "cycles-to-lockout into time-to-detect. The harness does NOT "
            "actually sleep this long between live cycles unless "
            "--pace-live is set; it multiplies the cycle count by this "
            "value to report the deployed cadence."
        ),
    )
    parser.add_argument(
        "--pace-live",
        action="store_true",
        help=(
            "In live mode, sleep --reauth-interval-s between cycles to "
            "mimic the real cadence (slow; off by default so a run is "
            "quick)."
        ),
    )
    parser.add_argument(
        "--impostor-pass-prob",
        type=float,
        default=0.0,
        help=(
            "policy mode only: probability an impostor probe slips through "
            "(an imperfect rejector). 0.0 = every impostor probe rejected, "
            "which locks via the 5-streak branch on cycle 5."
        ),
    )
    parser.add_argument(
        "--genuine-pass-prob",
        type=float,
        default=1.0,
        help=(
            "policy mode only: probability a genuine probe passes during "
            "the trust-building phase (1.0 = perfect acceptance)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed for the policy-mode probabilistic verdicts.",
    )
    parser.add_argument(
        "--genuine-window",
        type=Path,
        default=None,
        help=(
            "live mode: JSON file with a genuine keystroke window "
            "(list[list[float]]) for the trust-building phase. When omitted, "
            "a synthetic window is used (it may or may not pass the encoder)."
        ),
    )
    parser.add_argument(
        "--impostor-window",
        type=Path,
        default=None,
        help=(
            "live mode: JSON file with an impostor keystroke window "
            "(e.g. a different user's). When omitted, a synthetic window is "
            "used as the impostor."
        ),
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=60.0,
        help="Per-request HTTP timeout in seconds (live mode).",
    )
    parser.add_argument(
        "--no-reset-after",
        action="store_true",
        help=(
            "live mode: do NOT reset the user's trust state after the run. "
            "By default the harness resets at start and end to leave the "
            "account clean (the lockout would otherwise persist 5 min)."
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write the JSON summary (also printed).",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="local",
        help="Tag for the summary header (e.g. local, azure-dcsv3).",
    )
    return parser.parse_args(argv)


def _make_keystroke_window(
    sequence_length: int, num_features: int, offset: float
) -> list[list[float]]:
    """A deterministic well-formed synthetic keystroke window.

    `offset` shifts the pattern so a 'genuine' and an 'impostor' synthetic
    window differ; it does not guarantee the encoder accepts/rejects either
    (that depends on the enrolled template), which is why live mode prefers
    real windows via --genuine-window / --impostor-window.
    """
    window: list[list[float]] = []
    for i in range(sequence_length):
        row = [
            (float((i * 7 + j * 13) % 97) / 97.0 + 0.01 * (j + 1) + offset) % 1.0
            for j in range(num_features)
        ]
        window.append(row)
    return window


def _load_window(path: Path) -> list[list[float]]:
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, list) or not data or not isinstance(data[0], list):
        raise ValueError(
            f"{path}: expected a JSON list[list[float]] keystroke window"
        )
    return [[float(x) for x in row] for row in data]


def run_policy(args: argparse.Namespace) -> DetectionResult:
    """Predict cycles-to-lockout offline using the FR-8 policy.

    Replays --genuine-cycles passes (each passing with --genuine-pass-prob)
    then up to --max-impostor-cycles impostor probes (each passing with
    --impostor-pass-prob) and records when the local policy trips the lock.
    """
    rng = random.Random(args.seed)
    policy = TrustPolicy()
    cycles: list[CycleRecord] = []

    # Phase 1: genuine probes build trust toward 1.0.
    for i in range(args.genuine_cycles):
        passed = rng.random() < args.genuine_pass_prob
        policy.update(passed)
        cycles.append(
            CycleRecord(
                index=i,
                phase="genuine",
                passed=passed,
                trust_score=policy.trust_score,
                fail_streak=policy.fail_streak,
                locked=policy.locked,
            )
        )
        if policy.locked:
            # A genuine phase that locks means the encoder / pass-prob is
            # mis-set; report it rather than silently continuing.
            break

    impostor_cycles_to_lock: int | None = None
    if not policy.locked:
        # Phase 2: the hijack. Impostor probes are rejected (unless they
        # slip through with --impostor-pass-prob).
        for j in range(args.max_impostor_cycles):
            passed = rng.random() < args.impostor_pass_prob
            policy.update(passed)
            cycles.append(
                CycleRecord(
                    index=args.genuine_cycles + j,
                    phase="impostor",
                    passed=passed,
                    trust_score=policy.trust_score,
                    fail_streak=policy.fail_streak,
                    locked=policy.locked,
                )
            )
            if policy.locked:
                impostor_cycles_to_lock = j + 1
                break

    ttd = (
        impostor_cycles_to_lock * args.reauth_interval_s
        if impostor_cycles_to_lock is not None
        else None
    )
    return DetectionResult(
        locked=policy.locked,
        genuine_cycles=args.genuine_cycles,
        impostor_cycles_to_lock=impostor_cycles_to_lock,
        reauth_interval_s=args.reauth_interval_s,
        time_to_detect_s=ttd,
        cycles=cycles,
    )


def _authenticate_live(
    client: "httpx.Client",
    user_id: str,
    window: list[list[float]],
) -> tuple[bool, int]:
    """POST /authenticate. Returns (passed, http_status).

    A 423 (locked) is reported as passed=False with its status so the
    caller can detect the lockout from the response directly, in addition
    to reading /trust.
    """
    resp = client.post(
        "/authenticate", json={"user_id": user_id, "keystrokes": window}
    )
    if resp.status_code == 200:
        return bool(resp.json().get("passed", False)), 200
    return False, resp.status_code


def _read_trust_live(
    client: "httpx.Client", user_id: str
) -> tuple[float | None, int | None, bool]:
    """GET /trust/{user_id}. Returns (trust_score, fail_streak, locked)."""
    resp = client.get(f"/trust/{user_id}")
    if resp.status_code != 200:
        return None, None, False
    body = resp.json()
    return (
        body.get("trust_score"),
        body.get("fail_streak"),
        bool(body.get("locked", False)),
    )


def run_live(args: argparse.Namespace) -> DetectionResult:
    """Drive the deployed server through a genuine-then-impostor schedule."""
    if httpx is None:
        raise RuntimeError(
            "httpx is required for live mode; install it (already a "
            "project dependency)."
        )

    genuine_window = (
        _load_window(args.genuine_window)
        if args.genuine_window is not None
        else _make_keystroke_window(
            DEFAULT_SEQUENCE_LENGTH, DEFAULT_NUM_FEATURES, offset=0.0
        )
    )
    impostor_window = (
        _load_window(args.impostor_window)
        if args.impostor_window is not None
        else _make_keystroke_window(
            DEFAULT_SEQUENCE_LENGTH, DEFAULT_NUM_FEATURES, offset=0.41
        )
    )

    base_url = args.url.rstrip("/")
    cycles: list[CycleRecord] = []
    impostor_cycles_to_lock: int | None = None
    locked = False

    with httpx.Client(base_url=base_url, timeout=args.timeout_s) as client:
        # Start clean: clear any prior lockout / trust so the run is
        # reproducible. This is state mutation but it is restorative.
        client.post(f"/trust/{args.user_id}/reset")

        # Phase 1: genuine probes.
        for i in range(args.genuine_cycles):
            passed, status = _authenticate_live(
                client, args.user_id, genuine_window
            )
            trust_score, fail_streak, is_locked = _read_trust_live(
                client, args.user_id
            )
            cycles.append(
                CycleRecord(
                    index=i,
                    phase="genuine",
                    passed=passed,
                    trust_score=trust_score,
                    fail_streak=fail_streak,
                    locked=is_locked,
                    http_status=status,
                )
            )
            if is_locked or status == 423:
                locked = True
                break
            if args.pace_live:
                time.sleep(args.reauth_interval_s)

        # Phase 2: the hijack.
        if not locked:
            for j in range(args.max_impostor_cycles):
                passed, status = _authenticate_live(
                    client, args.user_id, impostor_window
                )
                trust_score, fail_streak, is_locked = _read_trust_live(
                    client, args.user_id
                )
                note = "server returned 423 lockout" if status == 423 else None
                cycles.append(
                    CycleRecord(
                        index=args.genuine_cycles + j,
                        phase="impostor",
                        passed=passed,
                        trust_score=trust_score,
                        fail_streak=fail_streak,
                        locked=is_locked or status == 423,
                        http_status=status,
                        note=note,
                    )
                )
                if is_locked or status == 423:
                    locked = True
                    impostor_cycles_to_lock = j + 1
                    break
                if args.pace_live:
                    time.sleep(args.reauth_interval_s)

        if not args.no_reset_after:
            client.post(f"/trust/{args.user_id}/reset")

    ttd = (
        impostor_cycles_to_lock * args.reauth_interval_s
        if impostor_cycles_to_lock is not None
        else None
    )
    return DetectionResult(
        locked=locked,
        genuine_cycles=args.genuine_cycles,
        impostor_cycles_to_lock=impostor_cycles_to_lock,
        reauth_interval_s=args.reauth_interval_s,
        time_to_detect_s=ttd,
        cycles=cycles,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    print(f"Mode:                {args.mode}")
    print(f"Genuine cycles:      {args.genuine_cycles}")
    print(f"Max impostor cycles: {args.max_impostor_cycles}")
    print(f"Re-auth interval:    {args.reauth_interval_s} s")
    if args.mode == "live":
        print(f"Target:              {args.url.rstrip('/')}")
        print(f"User:                {args.user_id}")

    if args.mode == "policy":
        result = run_policy(args)
    else:
        result = run_live(args)

    summary: dict[str, Any] = {
        "label": args.label,
        "mode": args.mode,
        "policy": {
            "alpha_pass": FR8_ALPHA_PASS,
            "alpha_fail": FR8_ALPHA_FAIL,
            "fail_streak_lock": FR8_FAIL_STREAK_LOCK,
            "trust_floor": FR8_TRUST_FLOOR,
        },
        "result": result.to_dict(),
    }
    if args.mode == "live":
        summary["url"] = args.url.rstrip("/")
        summary["user_id"] = args.user_id

    print("\nJSON summary:")
    print(json.dumps(summary, indent=2))

    if result.locked and result.impostor_cycles_to_lock is not None:
        print(
            f"\nLocked after {result.impostor_cycles_to_lock} impostor "
            f"cycle(s); time-to-detect "
            f"~{result.time_to_detect_s:.1f} s at a "
            f"{args.reauth_interval_s:.1f}s re-auth cadence."
        )
    else:
        print(
            "\nNot locked within the swept impostor cycles; raise "
            "--max-impostor-cycles or check the impostor window / pass-prob."
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nWrote summary to {args.out}")


if __name__ == "__main__":
    main()
