"""Concurrency / throughput benchmark for the FHE-FIDO-Bio authenticate path.

Fires N concurrent authenticate (or distance) requests at a configurable
server URL, sweeps a list of concurrency levels, and records, for each
level: throughput (matches/sec), per-request tail latency (p50/p95/p99),
and the error count. It then reports the saturation point -- the smallest
concurrency level past which throughput stops climbing.

This complements `scripts/measure_pipeline.py` (single-stream per-stage
latency, in-process) and `scripts/bench_distance_latency.py` (relative
host-CPU Dist^2 cost). Those two answer "how long is one cycle"; this one
answers "how many cycles per second does the deployed server sustain, and
where does it saturate". The output feeds a throughput-vs-concurrency
figure and a saturation-point line in the latency results.

Targeting matches the rest of the harness: it talks to the same HTTP
surface that `src/server/app.py` exposes (the VM 1 trusted authenticator),
specifically POST /authenticate and POST /authenticate/demo, plus GET
/health for the warm-up probe. Percentiles use the same nearest-rank
convention as `measure_pipeline._percentile` so numbers line up across
scripts.

Safety:
  * Default endpoint is /authenticate/demo, which runs the full
    encode -> blind distance -> judge pipeline but mutates NO server
    state (no trust EMA, no FR-8 lockout, no FR-9 template drift; see
    app.authenticate_demo). This makes a concurrency sweep repeatable
    and non-destructive against a live deployment.
  * The stateful /authenticate endpoint is opt-in via
    --endpoint authenticate. Driving genuine probes through it advances
    the trust EMA upward (a pass moves trust toward 1.0) and does not
    lock the account, but it is still real state mutation, so it is not
    the default.
  * No enroll, no reset, no template writes are ever issued.

This module never runs on import; call main() (or run as a script).

Example (does nothing until a server is actually reachable):
    python scripts/bench_concurrency.py \\
        --url http://<host>:8000 \\
        --user-id demo_user \\
        --concurrency 1,2,4,8,16,32 \\
        --iterations 200 \\
        --out docs/eval/m7_concurrency_azure.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import httpx
except ImportError:  # pragma: no cover - httpx is a declared dependency
    httpx = None  # type: ignore[assignment]


# Keystroke payload geometry. The trained keystroke encoder consumes a
# window of `sequence_length` events, each a `num_features`-wide row
# (configs/aalto.yaml: sequence_length=32, num_features=5). The harness
# only needs a *well-formed* payload to exercise the server path; the
# verdict it produces is irrelevant for a throughput measurement, so a
# fixed synthetic window is fine and keeps every request identical (which
# isolates server-side variance from payload variance).
DEFAULT_SEQUENCE_LENGTH = 32
DEFAULT_NUM_FEATURES = 5

# Concurrency sweep used when --concurrency is omitted. Powers of two up to
# 32 cover the typical single-vCPU saturation knee without hammering a
# shared deployment.
DEFAULT_CONCURRENCY_LEVELS = (1, 2, 4, 8, 16, 32)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Concurrency / throughput sweep for the authenticate path.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://127.0.0.1:8000",
        help="Base URL of the VM 1 trusted authenticator (no trailing slash).",
    )
    parser.add_argument(
        "--user-id",
        type=str,
        default="demo_user",
        help="An already-enrolled user id to authenticate against.",
    )
    parser.add_argument(
        "--endpoint",
        choices=("demo", "authenticate"),
        default="demo",
        help=(
            "Which path to hit. 'demo' = /authenticate/demo (stateless, "
            "non-destructive, default). 'authenticate' = /authenticate "
            "(advances FR-8 trust EMA; opt-in)."
        ),
    )
    parser.add_argument(
        "--concurrency",
        type=str,
        default=",".join(str(c) for c in DEFAULT_CONCURRENCY_LEVELS),
        help="Comma-separated concurrency levels to sweep, e.g. '1,2,4,8,16'.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=200,
        help="Total requests issued at each concurrency level.",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=DEFAULT_SEQUENCE_LENGTH,
        help="Rows in the synthetic keystroke window.",
    )
    parser.add_argument(
        "--num-features",
        type=int,
        default=DEFAULT_NUM_FEATURES,
        help="Feature columns per keystroke row.",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=60.0,
        help="Per-request HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help=(
            "Sequential warm-up requests before the sweep (pays one-time "
            "CKKS / CUDA / connection-pool costs that would skew the first "
            "concurrency level)."
        ),
    )
    parser.add_argument(
        "--saturation-tolerance",
        type=float,
        default=0.05,
        help=(
            "Relative throughput gain below which the next concurrency "
            "level counts as 'saturated' (0.05 = a <5%% improvement no "
            "longer counts as scaling)."
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write the JSON summary (also printed to stdout).",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="local",
        help="Tag for the summary header (e.g. local, azure-dcsv3).",
    )
    return parser.parse_args(argv)


def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile, matching measure_pipeline._percentile."""
    if not values:
        return float("nan")
    sorted_vals = sorted(values)
    k = max(
        0,
        min(len(sorted_vals) - 1, int(round(pct / 100.0 * (len(sorted_vals) - 1)))),
    )
    return sorted_vals[k]


def _make_keystroke_window(
    sequence_length: int, num_features: int
) -> list[list[float]]:
    """A deterministic, well-formed synthetic keystroke window.

    The values are arbitrary but vary across rows/columns so the payload
    is not a degenerate constant (the server rejects constant-timing
    enrollments, but /authenticate and /authenticate/demo accept any
    finite window). The exact verdict does not matter for throughput.
    """
    window: list[list[float]] = []
    for i in range(sequence_length):
        row = [
            float((i * 7 + j * 13) % 97) / 97.0 + 0.01 * (j + 1)
            for j in range(num_features)
        ]
        window.append(row)
    return window


@dataclass
class RequestOutcome:
    """One request's result: wall latency (ms), HTTP status, ok flag."""

    latency_ms: float
    status: int
    ok: bool
    error: str | None = None


@dataclass
class LevelResult:
    """Aggregated metrics for one concurrency level."""

    concurrency: int
    iterations: int
    ok_count: int
    error_count: int
    wall_seconds: float
    throughput_matches_per_s: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    max_ms: float
    errors_sample: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "concurrency": self.concurrency,
            "iterations": self.iterations,
            "ok_count": self.ok_count,
            "error_count": self.error_count,
            "wall_seconds": round(self.wall_seconds, 4),
            "throughput_matches_per_s": round(self.throughput_matches_per_s, 4),
            "latency_ms": {
                "p50": round(self.p50_ms, 3),
                "p95": round(self.p95_ms, 3),
                "p99": round(self.p99_ms, 3),
                "mean": round(self.mean_ms, 3),
                "max": round(self.max_ms, 3),
            },
            "errors_sample": self.errors_sample,
        }


def _build_request(args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    """Return (path, json_body) for one authenticate request."""
    path = "/authenticate/demo" if args.endpoint == "demo" else "/authenticate"
    body: dict[str, Any] = {
        "user_id": args.user_id,
        "keystrokes": _make_keystroke_window(
            args.sequence_length, args.num_features
        ),
    }
    return path, body


async def _one_request(
    client: "httpx.AsyncClient",
    path: str,
    body: dict[str, Any],
) -> RequestOutcome:
    t0 = time.perf_counter()
    try:
        resp = await client.post(path, json=body)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        ok = resp.status_code == 200
        err: str | None = None
        if not ok:
            # Truncate the body so a 423 lockout or 404 message is captured
            # without dumping a full stack trace into the summary.
            err = f"HTTP {resp.status_code}: {resp.text[:160]}"
        return RequestOutcome(
            latency_ms=latency_ms, status=resp.status_code, ok=ok, error=err
        )
    except Exception as exc:  # noqa: BLE001 - any transport error is a failed match
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RequestOutcome(
            latency_ms=latency_ms,
            status=0,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
        )


async def _run_level(
    client: "httpx.AsyncClient",
    path: str,
    body: dict[str, Any],
    concurrency: int,
    iterations: int,
) -> LevelResult:
    """Drive `iterations` requests with at most `concurrency` in flight.

    A bounded semaphore keeps exactly `concurrency` requests inflight so
    the level genuinely measures that load point rather than a burst of
    all `iterations` at once. Throughput is iterations / wall-clock for
    the whole level.
    """
    sem = asyncio.Semaphore(concurrency)

    async def _guarded() -> RequestOutcome:
        async with sem:
            return await _one_request(client, path, body)

    t0 = time.perf_counter()
    outcomes: list[RequestOutcome] = await asyncio.gather(
        *(_guarded() for _ in range(iterations))
    )
    wall_seconds = time.perf_counter() - t0

    ok_outcomes = [o for o in outcomes if o.ok]
    err_outcomes = [o for o in outcomes if not o.ok]
    # Latency percentiles over successful matches only; failed requests
    # carry no meaningful service latency and would distort the tail.
    ok_latencies = [o.latency_ms for o in ok_outcomes]
    throughput = len(ok_outcomes) / wall_seconds if wall_seconds > 0 else 0.0

    errors_sample = []
    for o in err_outcomes[:5]:
        if o.error:
            errors_sample.append(o.error)

    return LevelResult(
        concurrency=concurrency,
        iterations=iterations,
        ok_count=len(ok_outcomes),
        error_count=len(err_outcomes),
        wall_seconds=wall_seconds,
        throughput_matches_per_s=throughput,
        p50_ms=_percentile(ok_latencies, 50),
        p95_ms=_percentile(ok_latencies, 95),
        p99_ms=_percentile(ok_latencies, 99),
        mean_ms=statistics.mean(ok_latencies) if ok_latencies else float("nan"),
        max_ms=max(ok_latencies) if ok_latencies else float("nan"),
        errors_sample=errors_sample,
    )


async def _warm_up(
    client: "httpx.AsyncClient",
    path: str,
    body: dict[str, Any],
    n: int,
) -> None:
    """Sequential warm-up: probe /health, then n authenticate calls.

    The first authenticate pays one-time CKKS-context / model / connection
    costs we do not want polluting the lowest concurrency level. Failures
    here are tolerated (the server may be mid-init); the sweep that follows
    will surface a hard outage as error_count.
    """
    try:
        await client.get("/health")
    except Exception:  # noqa: BLE001 - health probe is best-effort
        pass
    for _ in range(max(0, n)):
        await _one_request(client, path, body)


def _find_saturation_point(
    levels: list[LevelResult], tolerance: float
) -> dict[str, Any]:
    """Smallest concurrency past which throughput stops climbing.

    Walk the levels in increasing concurrency. The saturation point is the
    concurrency at which the *next* higher level adds less than `tolerance`
    relative throughput (or throughput drops). If throughput keeps climbing
    through the last level, saturation was not reached in the swept range.
    """
    ordered = sorted(levels, key=lambda lv: lv.concurrency)
    peak = max((lv.throughput_matches_per_s for lv in ordered), default=0.0)
    for i in range(len(ordered) - 1):
        cur = ordered[i].throughput_matches_per_s
        nxt = ordered[i + 1].throughput_matches_per_s
        if cur <= 0:
            continue
        rel_gain = (nxt - cur) / cur
        if rel_gain < tolerance:
            return {
                "reached": True,
                "concurrency": ordered[i].concurrency,
                "throughput_matches_per_s": round(cur, 4),
                "peak_throughput_matches_per_s": round(peak, 4),
                "next_level_relative_gain": round(rel_gain, 4),
            }
    return {
        "reached": False,
        "concurrency": None,
        "throughput_matches_per_s": None,
        "peak_throughput_matches_per_s": round(peak, 4),
        "note": (
            "throughput still climbing at the highest swept concurrency; "
            "extend --concurrency to find the knee"
        ),
    }


async def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the full concurrency sweep and return the JSON-able summary."""
    if httpx is None:
        raise RuntimeError(
            "httpx is required for bench_concurrency; install it "
            "(it is already a project dependency)."
        )

    levels = [int(c) for c in args.concurrency.split(",") if c.strip()]
    if not levels:
        raise ValueError("--concurrency parsed to an empty list")
    base_url = args.url.rstrip("/")
    path, body = _build_request(args)

    results: list[LevelResult] = []
    timeout = httpx.Timeout(args.timeout_s)
    # One client (one connection pool) for the whole sweep; max_connections
    # is set above the largest level so the pool itself is never the
    # bottleneck under test.
    limits = httpx.Limits(max_connections=max(levels) + 8)
    async with httpx.AsyncClient(
        base_url=base_url, timeout=timeout, limits=limits
    ) as client:
        await _warm_up(client, path, body, args.warmup)
        for concurrency in levels:
            result = await _run_level(
                client, path, body, concurrency, args.iterations
            )
            results.append(result)
            print(
                f"  c={concurrency:<4d} "
                f"throughput={result.throughput_matches_per_s:8.2f} match/s  "
                f"p50={result.p50_ms:7.1f}  p95={result.p95_ms:7.1f}  "
                f"p99={result.p99_ms:7.1f}  errors={result.error_count}"
            )

    saturation = _find_saturation_point(results, args.saturation_tolerance)
    return {
        "label": args.label,
        "url": base_url,
        "endpoint": path,
        "stateful": args.endpoint == "authenticate",
        "user_id": args.user_id,
        "iterations_per_level": args.iterations,
        "concurrency_levels": levels,
        "levels": [r.to_dict() for r in results],
        "saturation": saturation,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    print(f"Target:        {args.url.rstrip('/')}")
    print(f"Endpoint:      {'/authenticate/demo' if args.endpoint == 'demo' else '/authenticate'}")
    print(f"User:          {args.user_id}")
    print(f"Concurrency:   {args.concurrency}")
    print(f"Iterations:    {args.iterations} per level")
    print(f"Label:         {args.label}")
    print("Sweeping...")

    summary = asyncio.run(run_sweep(args))

    print("\nJSON summary:")
    print(json.dumps(summary, indent=2))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nWrote summary to {args.out}")


if __name__ == "__main__":
    main()
