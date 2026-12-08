"""Standalone smoke script to verify EnclaveEngine + ThresholdJudge inside SGX.

When the FHE-FIDO-Bio pipeline is deployed on Intel SGX via Gramine,
this script is the entry point that proves the trusted-side components
(ONNX inference + CKKS encrypt + CKKS decrypt + threshold compare) run
correctly under the enclave's LibOS / hardware isolation boundary.

Invocation (production):
    gramine-sgx python3 -m src.enclave.sgx_smoke

Invocation (development without SGX hardware):
    gramine-direct python3 -m src.enclave.sgx_smoke
    or just: python3 -m src.enclave.sgx_smoke

The script:
1. Loads the deployed ONNX model + scaler bundle.
2. Loads metrics.json -> derives squared L2 threshold.
3. Initialises a CKKS context (this is where the secret key lives;
   in production this key would be sealed to the enclave's MRENCLAVE).
4. Generates two synthetic windows of "keystroke" features (genuine
   self-pair).
5. Runs the full trusted-side pipeline end-to-end once and prints
   timing + verdict + final distance squared.

The script's exit status is 0 only if every stage completes without
exception, so it doubles as a CI sanity check that the manifest
exposes everything the enclave needs at runtime.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Repo root resolution: when launched inside the Gramine manifest mount
# (/app), FHE_FIDO_REPO=/app is set by the manifest. When launched from
# a dev checkout, the cwd is the repo root. Both cases land here.
REPO_ROOT = Path(os.environ.get("FHE_FIDO_REPO", Path.cwd())).resolve()
# Always seed sys.path so that `from src...` imports resolve regardless
# of how Gramine sets the working directory inside the enclave.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.enclave.enclave_engine import EnclaveEngine  # noqa: E402
from src.enclave.threshold_judge import ThresholdJudge  # noqa: E402
from src.fhe.fhe_server import FHEServer  # noqa: E402


MODEL_DIR = REPO_ROOT / "models" / "aalto_supcon_20000u_T0p05_keyemb_ms_s0"
METRICS_PATH = (
    REPO_ROOT / "docs" / "eval" / "aalto_supcon_20000u_T0p05_keyemb_ms_s0" / "metrics.json"
)
SEQ_LEN = 16
NUM_FEATURES = 5
KEY_VOCAB_SIZE = 95


def _synthetic_window(seed: int) -> np.ndarray:
    """Build a (seq_len, 5) array roughly mirroring real keystroke timing."""
    rng = np.random.default_rng(seed)
    timing = rng.uniform(0.02, 0.25, size=(SEQ_LEN, 4)).astype(np.float32)
    key_ids = rng.integers(0, KEY_VOCAB_SIZE, size=SEQ_LEN).astype(np.float32)
    return np.concatenate([timing, key_ids[:, None]], axis=1)


def main() -> int:
    print("===========================================================")
    print("  FHE-FIDO-Bio · SGX smoke")
    print("===========================================================")
    print(f"  REPO_ROOT  = {REPO_ROOT}")
    print(f"  MODEL_DIR  = {MODEL_DIR}")
    print(f"  METRICS    = {METRICS_PATH}")
    print(f"  Python     = {sys.executable}")
    print()

    onnx_path = MODEL_DIR / "transformer_biencoder.onnx"
    scaler_path = MODEL_DIR / "scaler.pkl"
    for required in (onnx_path, scaler_path, METRICS_PATH):
        if not required.exists():
            print(f"FATAL: required file missing: {required}", file=sys.stderr)
            return 1

    # 1. Engine init (ONNX session + scaler bundle).
    t0 = time.perf_counter()
    engine = EnclaveEngine(
        model_path=onnx_path,
        embedding_dim=128,
        scaler_bundle_path=scaler_path,
        sequence_length=SEQ_LEN,
    )
    t_engine = time.perf_counter() - t0
    print(f"[ok] EnclaveEngine init  {t_engine * 1000:7.1f} ms")

    # 2. CKKS context + judge (this is where the secret key lives).
    t0 = time.perf_counter()
    server = FHEServer(poly_degree=16384, scale_bits=40, security_level=128)
    judge = ThresholdJudge.from_metrics_file(server.ctx, METRICS_PATH)
    t_ckks = time.perf_counter() - t0
    print(f"[ok] CKKS init + judge   {t_ckks * 1000:7.1f} ms")
    print(f"     threshold²        = {judge.threshold:.6f}")

    # 3. Enrol a synthetic user (template_emb computed inside enclave, then
    #    CKKS-encrypted before going to the FHE server).
    template_raw = _synthetic_window(seed=42)
    t0 = time.perf_counter()
    template_emb = engine.compute_embedding(template_raw)
    t_template = time.perf_counter() - t0
    print(f"[ok] template embed      {t_template * 1000:7.1f} ms"
          f"   ‖e‖={np.linalg.norm(template_emb):.4f}")

    t0 = time.perf_counter()
    server.enroll_user("smoke_user", template_emb.astype(np.float64))
    t_enroll = time.perf_counter() - t0
    print(f"[ok] CKKS enroll         {t_enroll * 1000:7.1f} ms")

    # 4. Authenticate with a fresh genuine sample (same seed family).
    live_raw = _synthetic_window(seed=43)
    t0 = time.perf_counter()
    live_emb = engine.compute_embedding(live_raw)
    t_live = time.perf_counter() - t0
    print(f"[ok] live embed          {t_live * 1000:7.1f} ms"
          f"   ‖e‖={np.linalg.norm(live_emb):.4f}")

    t0 = time.perf_counter()
    ct_live = server.ctx.encrypt(live_emb.astype(np.float64))
    t_enc = time.perf_counter() - t0
    print(f"[ok] CKKS encrypt        {t_enc * 1000:7.1f} ms")

    t0 = time.perf_counter()
    ct_dist = server.compute_distance("smoke_user", ct_live)
    t_dist = time.perf_counter() - t0
    print(f"[ok] FHE distance²       {t_dist * 1000:7.1f} ms"
          f"   (untrusted-side compute)")

    t0 = time.perf_counter()
    verdict = judge.judge(ct_dist)
    t_judge = time.perf_counter() - t0
    print(f"[ok] CKKS decrypt+thr    {t_judge * 1000:7.1f} ms")

    print()
    print("===========================================================")
    print(f"  Verdict        = {'PASS' if verdict.passed else 'FAIL'}")
    print(f"  Distance²      = {verdict.distance_squared:.6f}")
    print(f"  Threshold²     = {judge.threshold:.6f}")
    margin = verdict.distance_squared - judge.threshold
    print(f"  Margin         = {margin:+.6f}")
    total = (t_engine + t_ckks + t_template + t_enroll
             + t_live + t_enc + t_dist + t_judge)
    print(f"  E2E total      = {total * 1000:.1f} ms")
    print("===========================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
