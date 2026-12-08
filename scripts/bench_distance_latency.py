"""Benchmark the encrypted distance² latency (NFR-2).

Times the homomorphic Dist² op for three return-compression strategies
on the deployed CKKS parameters. The dominant cost is the log2(dim)
key-switch rotation-sum; compressing the ciphertext to a single RNS
limb BEFORE the rotations (the deployed default) makes each rotation
cheaper.

This measures relative wall-clock on the host CPU, not the deployment VM;
NFR-2 (< 200 ms per cycle) is governed by the server-side Dist² on
the deployment VM and is not met -- this quantifies how much the compression
lever shaves off the dominant term. Run:
  .venv/bin/python scripts/bench_distance_latency.py [--iters N]
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from src.fhe.ckks_context import create_ckks_context
from src.fhe.ckks_ops import encrypted_distance_squared


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _bench(ctx, pairs, compress_to, label: str) -> float:
    cc = ctx.crypto_context
    for ca, cb in pairs[:3]:  # warmup
        encrypted_distance_squared(cc, ca, cb, vector_dim=128, compress_to=compress_to)
    t0 = time.perf_counter()
    for ca, cb in pairs:
        encrypted_distance_squared(cc, ca, cb, vector_dim=128, compress_to=compress_to)
    ms = (time.perf_counter() - t0) * 1000.0 / len(pairs)
    print(f"  {label:32s} {ms:6.1f} ms/op")
    return ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=15)
    args = ap.parse_args()

    ctx = create_ckks_context(
        poly_degree=16384, scale_bits=40, security_level=128, embedding_dim=128
    )
    rng = np.random.default_rng(0)
    pairs = [
        (ctx.encrypt(_unit(rng.standard_normal(128))),
         ctx.encrypt(_unit(rng.standard_normal(128))))
        for _ in range(args.iters)
    ]

    print(f"encrypted Dist² latency (N=16384, dim=128, iters={args.iters})")
    no_c = _bench(ctx, pairs, None, "no compression (2-limb rotate)")
    deployed = _bench(ctx, pairs, 1, "compress-then-rotate (deployed)")
    print(f"  speedup vs no-compression: {no_c / deployed:.2f}x")


if __name__ == "__main__":
    main()
