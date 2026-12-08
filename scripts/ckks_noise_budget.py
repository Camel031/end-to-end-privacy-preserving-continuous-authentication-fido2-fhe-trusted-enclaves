"""Measure the CKKS approximation-noise margin for the distance² pipeline.

The threshold comparison Dist² < τ is only safe if the CKKS
approximation error on Dist² is far smaller than the gap between a
genuine/impostor distance and τ. This script quantifies that margin
empirically on the deployed parameters (N=16384, Δ=2^40, depth=2),
for both the compressed return ciphertext and the uncompressed
one, and for the earlier masked path (Dist²+r_n vs τ+r_n).

It writes docs/eval/ckks_noise_budget.json and prints a summary table.
Run: .venv/bin/python scripts/ckks_noise_budget.py [--trials N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.fhe.ckks_context import create_ckks_context
from src.fhe.ckks_ops import encrypted_distance_squared


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _abs_errors(ctx, dim: int, trials: int, compress_to, rng) -> np.ndarray:
    """|FHE Dist² - plaintext Dist²| over `trials` random unit-vector pairs."""
    errs = []
    for _ in range(trials):
        a = _unit(rng.standard_normal(dim))
        b = _unit(rng.standard_normal(dim))
        ct = encrypted_distance_squared(
            ctx.crypto_context,
            ctx.encrypt(a),
            ctx.encrypt(b),
            vector_dim=dim,
            compress_to=compress_to,
        )
        fhe = ctx.decrypt(ct)[0]
        exact = float(np.sum((a - b) ** 2))
        errs.append(abs(fhe - exact))
    return np.asarray(errs)


def _masked_errors(ctx, dim: int, trials: int, rng) -> np.ndarray:
    """|(Dist²+r_n) - (Dist²_exact + r_n)| for the masked comparison path."""
    cc = ctx.crypto_context
    slots = cc.GetRingDimension() // 2
    errs = []
    for _ in range(trials):
        a = _unit(rng.standard_normal(dim))
        b = _unit(rng.standard_normal(dim))
        ct = encrypted_distance_squared(
            cc, ctx.encrypt(a), ctx.encrypt(b), vector_dim=dim, compress_to=1
        )
        r_n = float(rng.integers(0, 1_000_000)) / 1000.0  # uniform [0, 1000)
        pt = cc.MakeCKKSPackedPlaintext([r_n] + [0.0] * (slots - 1))
        masked = cc.EvalAdd(ct, cc.Encrypt(ctx.public_key, pt))
        got = ctx.decrypt(masked)[0]
        exact = float(np.sum((a - b) ** 2)) + r_n
        errs.append(abs(got - exact))
    return np.asarray(errs)


def _summary(errs: np.ndarray) -> dict:
    return {
        "max": float(errs.max()),
        "mean": float(errs.mean()),
        "p99": float(np.percentile(errs, 99)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--threshold-squared", type=float, default=0.30)
    ap.add_argument(
        "--out", type=Path, default=Path("docs/eval/ckks_noise_budget.json")
    )
    args = ap.parse_args()

    params = dict(poly_degree=16384, scale_bits=40, security_level=128, mult_depth=2)
    ctx = create_ckks_context(embedding_dim=args.dim, **params)
    rng = np.random.default_rng(20260604)

    compressed = _summary(_abs_errors(ctx, args.dim, args.trials, 1, rng))
    full = _summary(_abs_errors(ctx, args.dim, args.trials, None, rng))
    masked = _summary(_masked_errors(ctx, args.dim, args.trials, rng))

    tau = args.threshold_squared
    result = {
        "params": params,
        "dim": args.dim,
        "trials": args.trials,
        "threshold_squared": tau,
        "abs_error": {"compressed_1_limb": compressed, "uncompressed": full},
        "masked_path_abs_error": masked,
        "margin_ratio_threshold_over_maxerr": {
            "compressed_1_limb": tau / compressed["max"],
            "uncompressed": tau / full["max"],
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))

    print(f"CKKS noise budget  (N={params['poly_degree']}, "
          f"Δ=2^{params['scale_bits']}, depth={params['mult_depth']}, "
          f"dim={args.dim}, trials={args.trials})")
    print(f"  threshold² τ = {tau}")
    print(f"  |err| compressed-1-limb : max={compressed['max']:.2e} "
          f"mean={compressed['mean']:.2e} p99={compressed['p99']:.2e}")
    print(f"  |err| uncompressed      : max={full['max']:.2e} "
          f"mean={full['mean']:.2e} p99={full['p99']:.2e}")
    print(f"  |err| masked (+r_n)     : max={masked['max']:.2e} "
          f"mean={masked['mean']:.2e} p99={masked['p99']:.2e}")
    print(f"  margin τ / max|err| (compressed) = "
          f"{tau / compressed['max']:.1f}x")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
