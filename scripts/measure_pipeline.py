"""Measure per-stage latency and ciphertext bandwidth for the FHE pipeline.

Drives the same components that `src/server/app.py` wires up (engine,
FHE server, judge) directly in-process and records timing for each
stage of an authenticate call. Output is a markdown report comparing
the measured numbers against NFR-2 (< 200 ms / cycle) and NFR-3
(< 1 KB / cycle uplink).

Usage:
    python -m scripts.measure_pipeline \\
        --config configs/deploy.yaml \\
        --iters 50 \\
        --out docs/eval/b1_latency_local.md
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml


SPLITS_FILE_DEFAULT = Path("docs/eval/aalto_splits_20000u.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/deploy.yaml"))
    parser.add_argument("--iters", type=int, default=50,
                        help="Number of authenticate iterations to measure")
    parser.add_argument("--out", type=Path, default=Path("docs/eval/b1_latency_local.md"))
    parser.add_argument("--splits-file", type=Path, default=SPLITS_FILE_DEFAULT,
                        help="Aalto split index (used to pick held-out test users)")
    parser.add_argument("--label", type=str, default="local",
                        help="Tag for the report header (e.g. local, azure-dcsv3)")
    return parser.parse_args()


def _load_two_test_users_windows(cfg: dict, splits_file: Path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return two lists of windowed feature arrays for two test-split users."""
    from src.data.aalto_loader import load_user_file
    from src.data.dataset_split import load_split_index
    from src.data.window_sampler import make_windows

    if not splits_file.exists():
        raise FileNotFoundError(f"split index missing at {splits_file}")
    idx = load_split_index(splits_file)
    candidate_users: list[str] = idx.get("test", [])
    if len(candidate_users) < 2:
        raise RuntimeError("need at least 2 test users in the split index")

    files_dir = Path(cfg["data"]["aalto_files_dir"])
    seq_len = cfg["data"]["sequence_length"]
    stride = cfg["data"]["aalto_window_stride"]
    pad_remainder = cfg["data"]["aalto_pad_remainder"]
    use_key_emb = cfg["data"]["use_key_embedding"]

    selected: list[list[np.ndarray]] = []
    for uid in candidate_users:
        path = files_dir / f"{uid}.txt"
        if not path.exists():
            continue
        sects = load_user_file(path, key_id_passthrough=use_key_emb)
        windows: list[np.ndarray] = []
        for sect in sects:
            windows.extend(make_windows(sect, seq_len, stride, pad_remainder))
        if len(windows) >= 4:
            selected.append(windows)
        if len(selected) >= 2:
            break
    if len(selected) < 2:
        raise RuntimeError("could not find two users with >= 4 windows each")
    return selected[0], selected[1]


def _ciphertext_bytes(cc, ciphertext) -> int:
    """Ciphertext byte count via `openfhe.Serialize(obj, BINARY) -> bytes`.

    Returns 0 if serialization is not available so the report can fall
    back to "unmeasured" without failing the run.
    """
    try:
        import openfhe
    except ImportError:
        return 0
    try:
        blob = openfhe.Serialize(ciphertext, openfhe.BINARY)
        return len(blob)
    except Exception:
        return 0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    sorted_vals = sorted(values)
    k = max(0, min(len(sorted_vals) - 1, int(round(pct / 100.0 * (len(sorted_vals) - 1)))))
    return sorted_vals[k]


def _stats_block(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": float("nan"), "median": float("nan"),
                "p95": float("nan"), "p99": float("nan"),
                "min": float("nan"), "max": float("nan")}
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "p95": _percentile(values, 95),
        "p99": _percentile(values, 99),
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print(f"Loading config:  {args.config}")
    print(f"Iterations:      {args.iters}")
    print(f"Output:          {args.out}")
    print(f"Label:           {args.label}")

    from src.enclave.enclave_engine import EnclaveEngine
    from src.enclave.threshold_judge import ThresholdJudge
    from src.fhe.fhe_server import FHEServer

    onnx_path = Path(cfg["enclave"]["model_path"])
    scaler_path = Path(cfg["enclave"]["scaler_bundle_path"])
    metrics_path = Path(cfg["enclave"]["metrics_path"])
    for p in [onnx_path, scaler_path, metrics_path]:
        if not p.exists():
            raise FileNotFoundError(f"deploy artifact missing: {p}")

    engine = EnclaveEngine(
        model_path=onnx_path,
        embedding_dim=cfg["model"]["embedding_dim"],
        scaler_bundle_path=scaler_path,
        sequence_length=cfg["data"]["sequence_length"],
    )
    print("Initialising CKKS context (slow on first call)...")
    t_ckks0 = time.perf_counter()
    server = FHEServer(
        poly_degree=cfg["fhe"]["poly_degree"],
        scale_bits=cfg["fhe"]["scale_bits"],
        security_level=cfg["fhe"]["security_level"],
    )
    judge = ThresholdJudge.from_metrics_file(ctx=server.ctx, metrics_path=metrics_path)
    ckks_setup_sec = time.perf_counter() - t_ckks0
    print(f"CKKS context ready in {ckks_setup_sec:.2f} s; threshold = {judge.threshold:.6f}")

    windows_a, windows_b = _load_two_test_users_windows(cfg, args.splits_file)
    template_window = windows_a[0]
    live_windows = windows_a[1:]  # rotate through the rest as live samples
    impostor_windows = windows_b

    template_embedding = engine.compute_embedding(template_window)
    server.enroll_user("perf_user", template_embedding.astype(np.float64))

    # Warm-up: first call pays one-time CUDA / OpenFHE memory allocation
    # costs we don't want polluting the percentiles.
    warm_window = live_windows[0]
    warm_emb = engine.compute_embedding(warm_window)
    warm_ct = server.ctx.encrypt(warm_emb.astype(np.float64))
    server.compute_distance("perf_user", warm_ct)
    print("Warm-up complete")

    inf_ms: list[float] = []
    enc_ms: list[float] = []
    dist_ms: list[float] = []
    judge_ms: list[float] = []
    total_ms: list[float] = []
    uplink_bytes_samples: list[int] = []
    downlink_bytes_samples: list[int] = []
    verdicts: list[tuple[bool, float]] = []  # (passed, distance_squared)

    # Cycle between genuine and impostor windows so the FHE distance
    # actually changes from iteration to iteration.
    rotation = []
    for i in range(args.iters):
        if i % 2 == 0:
            rotation.append(live_windows[i % len(live_windows)])
        else:
            rotation.append(impostor_windows[i % len(impostor_windows)])

    for i, window in enumerate(rotation):
        t0 = time.perf_counter()
        live_emb = engine.compute_embedding(window)
        t_inf = time.perf_counter()
        ct_live = server.ctx.encrypt(live_emb.astype(np.float64))
        t_enc = time.perf_counter()
        ct_dist = server.compute_distance("perf_user", ct_live)
        t_dist = time.perf_counter()
        result = judge.judge(ct_dist)
        t_judge = time.perf_counter()

        inf_ms.append((t_inf - t0) * 1000.0)
        enc_ms.append((t_enc - t_inf) * 1000.0)
        dist_ms.append((t_dist - t_enc) * 1000.0)
        judge_ms.append((t_judge - t_dist) * 1000.0)
        total_ms.append((t_judge - t0) * 1000.0)
        verdicts.append((result.passed, result.distance_squared))

        # Sample bandwidth on iteration 0 and a few interior iters.
        if i in (0, args.iters // 2, args.iters - 1):
            up = _ciphertext_bytes(server.ctx.crypto_context, ct_live)
            down = _ciphertext_bytes(server.ctx.crypto_context, ct_dist)
            if up:
                uplink_bytes_samples.append(up)
            if down:
                downlink_bytes_samples.append(down)

    stats = {
        "onnx_inference_ms": _stats_block(inf_ms),
        "ckks_encrypt_ms": _stats_block(enc_ms),
        "fhe_distance_ms": _stats_block(dist_ms),
        "threshold_judge_ms": _stats_block(judge_ms),
        "total_ms": _stats_block(total_ms),
    }

    nfr2_target_ms = 200.0
    nfr3_target_bytes = 1024
    total_p95 = stats["total_ms"]["p95"]
    nfr2_pass = total_p95 < nfr2_target_ms
    max_uplink = max(uplink_bytes_samples) if uplink_bytes_samples else 0
    nfr3_pass = (0 < max_uplink < nfr3_target_bytes)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        f.write(f"# B1 Pipeline Latency / Bandwidth Report ({args.label})\n\n")
        f.write(f"- Config: `{args.config}`\n")
        f.write(f"- Iterations: {args.iters}\n")
        f.write(f"- CKKS context setup: {ckks_setup_sec:.2f} s (one-time)\n")
        f.write(f"- Threshold (squared L2): {judge.threshold:.6f}\n\n")

        f.write("## Per-stage latency (ms)\n\n")
        f.write("| Stage | mean | median | p95 | p99 | min | max |\n")
        f.write("|-------|-----:|-------:|----:|----:|----:|----:|\n")
        for name, s in stats.items():
            f.write(
                f"| {name} | {s['mean']:.2f} | {s['median']:.2f} | "
                f"{s['p95']:.2f} | {s['p99']:.2f} | {s['min']:.2f} | {s['max']:.2f} |\n"
            )
        f.write("\n")

        f.write("## Bandwidth (bytes per cycle)\n\n")
        f.write("| Direction | sample 1 | sample mid | sample last | max |\n")
        f.write("|-----------|---------:|-----------:|------------:|----:|\n")
        if uplink_bytes_samples:
            up_pad = uplink_bytes_samples + [0] * (3 - len(uplink_bytes_samples))
            f.write(f"| Uplink (encrypted embedding) | {up_pad[0]:,} | {up_pad[1]:,} | {up_pad[2]:,} | {max_uplink:,} |\n")
        else:
            f.write("| Uplink | (unavailable -- openfhe.Serialize returned 0) | | | |\n")
        if downlink_bytes_samples:
            dn_pad = downlink_bytes_samples + [0] * (3 - len(downlink_bytes_samples))
            f.write(f"| Downlink (encrypted distance) | {dn_pad[0]:,} | {dn_pad[1]:,} | {dn_pad[2]:,} | {max(downlink_bytes_samples):,} |\n")
        else:
            f.write("| Downlink | (unavailable) | | | |\n")
        f.write("\n")

        f.write("## NFR comparison\n\n")
        f.write("| NFR | Target | Measured | Status |\n")
        f.write("|-----|-------:|---------:|--------|\n")
        f.write(
            f"| NFR-2 latency / cycle | < {nfr2_target_ms:.0f} ms | "
            f"p95 {total_p95:.2f} ms | {'PASS' if nfr2_pass else 'FAIL'} |\n"
        )
        if max_uplink:
            f.write(
                f"| NFR-3 bandwidth / cycle | < {nfr3_target_bytes:,} B | "
                f"max {max_uplink:,} B | {'PASS' if nfr3_pass else 'FAIL (expected without transciphering)'} |\n"
            )
        else:
            f.write(f"| NFR-3 bandwidth / cycle | < {nfr3_target_bytes:,} B | unmeasured | n/a |\n")
        f.write("\n")

        passed_count = sum(1 for v, _ in verdicts if v)
        f.write(f"## Verdict distribution\n\n")
        f.write(f"Out of {len(verdicts)} authenticate calls (alternating genuine / impostor sources):\n\n")
        f.write(f"- Passed: {passed_count} ({passed_count / len(verdicts) * 100:.1f}%)\n")
        f.write(f"- Rejected: {len(verdicts) - passed_count} ({(len(verdicts) - passed_count) / len(verdicts) * 100:.1f}%)\n\n")

        d_min = min(d for _, d in verdicts)
        d_max = max(d for _, d in verdicts)
        d_mean = statistics.mean(d for _, d in verdicts)
        f.write(
            f"Decrypted distance² range: [{d_min:.4f}, {d_max:.4f}], mean {d_mean:.4f}\n"
        )

    summary = {
        "iters": args.iters,
        "ckks_setup_sec": ckks_setup_sec,
        "stats": stats,
        "uplink_bytes_samples": uplink_bytes_samples,
        "downlink_bytes_samples": downlink_bytes_samples,
        "max_uplink_bytes": max_uplink,
        "nfr2_target_ms": nfr2_target_ms,
        "nfr2_pass": nfr2_pass,
        "nfr3_target_bytes": nfr3_target_bytes,
        "nfr3_pass": nfr3_pass,
        "threshold_squared": judge.threshold,
    }
    summary_path = args.out.with_suffix(".json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote report to {args.out}")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
