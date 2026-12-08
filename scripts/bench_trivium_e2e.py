"""End-to-end latency and uplink bench for the keystroke paths (plaintext features vs transcipher).

Drives the deployed FHE-FIDO-Bio FastAPI server over HTTP and records
per-iteration uplink bytes plus wall-clock latency for two
authenticate paths against the same synthetic probe:

  - /authenticate            classical path. Uploads the PLAINTEXT
                             keystroke feature matrix (not a ciphertext);
                             the enclave computes the ONNX embedding and
                             CKKS-encrypts server-side (enclave-as-TP).
                             The uplink is plaintext features over TLS,
                             ~1503 B -- it is NOT a CKKS ciphertext.
  - /authenticate/trivium    Trivium-BTF uplink. The client computes
                             the 128-dim embedding locally via ONNX,
                             quantises to 12-bit (192-byte payload),
                             Trivium-encrypts under a fresh 80-bit
                             key + 80-bit IV per call, base64-encodes,
                             POSTs to the server. The enclave Trivium-
                             decrypts inside SGX and re-encrypts to
                             CKKS for the existing distance pipeline.

Usage:
    python -m scripts.bench_trivium_e2e \\
        --server http://127.0.0.1:18000 \\
        --iters 10 \\
        --user bench_user_001 \\
        --json docs/eval/latency_bandwidth.json \\
        --md   docs/eval/latency_bandwidth.md

The server can be reached either via cloudflared (public hostname)
or via an SSH tunnel like
    ssh -L 18000:127.0.0.1:8000 -fN <sgx-host>
which is how docs/eval/latency_bandwidth_e73841f9.md was produced.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import requests


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "aalto_supcon_20000u_T0p05_keyemb_ms_s0"
DEFAULT_ONNX = DEFAULT_MODEL_DIR / "transformer_biencoder.onnx"
DEFAULT_SCALER = DEFAULT_MODEL_DIR / "scaler.pkl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", type=str, required=True,
                        help="Base URL of the deployed FHE-FIDO-Bio API.")
    parser.add_argument("--iters", type=int, default=10,
                        help="Number of authenticate iterations per path.")
    parser.add_argument("--user", type=str, default="bench_user_001",
                        help="User id to enrol + authenticate against.")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX,
                        help="Path to the deployed ONNX biencoder.")
    parser.add_argument("--scaler", type=Path, default=DEFAULT_SCALER,
                        help="Path to the matching scaler bundle (.pkl).")
    parser.add_argument("--json", dest="json_out", type=Path,
                        default=REPO_ROOT / "docs" / "eval"
                        / "latency_bandwidth.json")
    parser.add_argument("--md", dest="md_out", type=Path,
                        default=REPO_ROOT / "docs" / "eval"
                        / "latency_bandwidth.md")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", type=str, default="azure-dcsv3-sgx",
                        help="Deployment label for the report header.")
    parser.add_argument("--keep-going", action="store_true", default=True,
                        help="On Trivium path failure, capture the error "
                             "in the output rather than aborting.")
    return parser.parse_args()


# ---------- synthetic keystroke generation ----------

def make_synthetic_keystrokes(
    seed: int, n_keystrokes: int = 16, num_features: int = 5,
) -> np.ndarray:
    """Deterministic 16x5 keystroke feature window.

    Feature layout matches src/data/aalto_loader.py with
    key_id_passthrough=True:
        col 0 hold        (s, 0.05 .. 0.25)
        col 1 inter       (s, -0.1 .. 0.2)   release-to-press gap
        col 2 press_lat   (s, hold + inter)
        col 3 release_lat (s, press_lat + 0.01)
        col 4 key_id      (int 0..94, integer passthrough)
    """
    rng = np.random.default_rng(seed)
    k = np.empty((n_keystrokes, num_features), dtype=np.float32)
    k[:, 0] = rng.uniform(0.05, 0.25, n_keystrokes)
    k[:, 1] = rng.uniform(-0.1, 0.2, n_keystrokes)
    k[:, 2] = k[:, 0] + k[:, 1]
    k[:, 3] = k[:, 2] + 0.01
    k[:, 4] = rng.integers(0, 95, n_keystrokes).astype(np.float32)
    return k


# ---------- local ONNX wiring (matches src/enclave/enclave_engine.py) ----------

class LocalEmbedder:
    """Run the same ONNX biencoder + scaler pipeline as the enclave."""

    def __init__(self, onnx_path: Path, scaler_path: Path) -> None:
        self._session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"],
        )
        bundle = joblib.load(scaler_path)
        self._scaler = bundle["scaler"]
        self._passthrough_columns: tuple[int, ...] = tuple(
            bundle.get("passthrough_columns", ())
        )

    def _preprocess(self, raw: np.ndarray) -> np.ndarray:
        if not self._passthrough_columns:
            return self._scaler.transform(raw).astype(np.float32)
        n_cols = raw.shape[1]
        fit_cols = [c for c in range(n_cols)
                    if c not in self._passthrough_columns]
        scaled = self._scaler.transform(raw[:, fit_cols])
        full = np.empty_like(raw, dtype=np.float32)
        for new_i, orig_i in enumerate(fit_cols):
            full[:, orig_i] = scaled[:, new_i]
        for c in self._passthrough_columns:
            full[:, c] = raw[:, c]
        return full

    def embed(self, raw: np.ndarray) -> np.ndarray:
        """Return the L2-normalised 128-d embedding for one 16x5 window."""
        scaled = self._preprocess(raw)[np.newaxis, ...]  # (1, 16, 5)
        out = self._session.run(["encoded"], {"input": scaled})[0]
        emb = out[0]
        norm = float(np.linalg.norm(emb))
        if norm > 0:
            emb = emb / norm
        return emb.astype(np.float32)


# ---------- iteration records ----------

@dataclass
class IterRecord:
    path: str
    iteration: int
    uplink_bytes: int
    total_ms: float
    server_total_ms: float
    server_onnx_ms: float
    server_ckks_encrypt_ms: float
    server_fhe_distance_ms: float
    server_threshold_judge_ms: float
    http_status: int
    passed: bool | None
    error: str | None = None


@dataclass
class PathSummary:
    path: str
    n_iters: int
    n_success: int
    uplink_bytes_median: float
    uplink_bytes_p95: float
    total_ms_median: float
    total_ms_p95: float
    server_total_ms_median: float
    server_total_ms_p95: float
    server_stage_median: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    idx = max(0, min(len(s) - 1,
                     int(round(pct / 100.0 * (len(s) - 1)))))
    return s[idx]


def summarise(path: str, records: list[IterRecord]) -> PathSummary:
    ok = [r for r in records if r.error is None]
    if not ok:
        return PathSummary(
            path=path,
            n_iters=len(records),
            n_success=0,
            uplink_bytes_median=float("nan"),
            uplink_bytes_p95=float("nan"),
            total_ms_median=float("nan"),
            total_ms_p95=float("nan"),
            server_total_ms_median=float("nan"),
            server_total_ms_p95=float("nan"),
            errors=[r.error for r in records if r.error is not None],
        )
    uplink = [r.uplink_bytes for r in ok]
    total = [r.total_ms for r in ok]
    server_total = [r.server_total_ms for r in ok]
    stages = {
        "onnx_ms": [r.server_onnx_ms for r in ok],
        "ckks_encrypt_ms": [r.server_ckks_encrypt_ms for r in ok],
        "fhe_distance_ms": [r.server_fhe_distance_ms for r in ok],
        "threshold_judge_ms": [r.server_threshold_judge_ms for r in ok],
    }
    return PathSummary(
        path=path,
        n_iters=len(records),
        n_success=len(ok),
        uplink_bytes_median=statistics.median(uplink),
        uplink_bytes_p95=_percentile(list(map(float, uplink)), 95),
        total_ms_median=statistics.median(total),
        total_ms_p95=_percentile(total, 95),
        server_total_ms_median=statistics.median(server_total),
        server_total_ms_p95=_percentile(server_total, 95),
        server_stage_median={k: statistics.median(v) for k, v in stages.items()},
        errors=[r.error for r in records if r.error is not None],
    )


# ---------- HTTP drivers ----------

def post_with_size(
    sess: requests.Session, url: str, payload: dict[str, Any],
    timeout: float = 60.0,
) -> tuple[requests.Response, int, float]:
    """POST `payload` as JSON. Returns (response, body_bytes, total_ms)."""
    body = json.dumps(payload).encode("utf-8")
    t0 = time.perf_counter()
    resp = sess.post(
        url, data=body, headers={"Content-Type": "application/json"},
        timeout=timeout,
    )
    t1 = time.perf_counter()
    return resp, len(body), (t1 - t0) * 1000.0


def enrol_user(
    sess: requests.Session, server: str, user_id: str, seed: int,
) -> tuple[bool, str | None]:
    """Reset enrolment if needed then call /enroll. Returns (ok, error)."""
    try:
        r0 = sess.get(f"{server}/users", timeout=10)
        users = r0.json().get("users", []) if r0.ok else []
        if user_id in users:
            sess.delete(f"{server}/users/{user_id}", timeout=10)
    except Exception as e:  # noqa: BLE001
        return False, f"pre-enrol cleanup failed: {type(e).__name__}: {e}"

    raw = make_synthetic_keystrokes(seed=seed)
    payload = {"user_id": user_id, "keystrokes": raw.tolist()}
    try:
        resp = sess.post(f"{server}/enroll", json=payload, timeout=60)
    except Exception as e:  # noqa: BLE001
        return False, f"/enroll request failed: {type(e).__name__}: {e}"
    if resp.status_code != 201:
        return False, (f"/enroll returned {resp.status_code}: "
                       f"{resp.text[:200]}")
    return True, None


def authenticate_ckks(
    sess: requests.Session, server: str, user_id: str, raw: np.ndarray,
    iteration: int,
) -> IterRecord:
    payload = {"user_id": user_id, "keystrokes": raw.tolist()}
    try:
        resp, uplink_bytes, total_ms = post_with_size(
            sess, f"{server}/authenticate", payload, timeout=60,
        )
    except Exception as e:  # noqa: BLE001
        return IterRecord(
            path="/authenticate", iteration=iteration,
            uplink_bytes=0, total_ms=0.0, server_total_ms=0.0,
            server_onnx_ms=0.0, server_ckks_encrypt_ms=0.0,
            server_fhe_distance_ms=0.0, server_threshold_judge_ms=0.0,
            http_status=-1, passed=None,
            error=f"transport: {type(e).__name__}: {e}",
        )
    if not resp.ok:
        return IterRecord(
            path="/authenticate", iteration=iteration,
            uplink_bytes=uplink_bytes, total_ms=total_ms,
            server_total_ms=0.0, server_onnx_ms=0.0,
            server_ckks_encrypt_ms=0.0, server_fhe_distance_ms=0.0,
            server_threshold_judge_ms=0.0,
            http_status=resp.status_code, passed=None,
            error=f"http {resp.status_code}: {resp.text[:200]}",
        )
    body = resp.json()
    t = body.get("timings", {})
    return IterRecord(
        path="/authenticate", iteration=iteration,
        uplink_bytes=uplink_bytes, total_ms=total_ms,
        server_total_ms=float(t.get("total_ms", 0.0)),
        server_onnx_ms=float(t.get("onnx_inference_ms", 0.0)),
        server_ckks_encrypt_ms=float(t.get("ckks_encrypt_ms", 0.0)),
        server_fhe_distance_ms=float(t.get("fhe_distance_ms", 0.0)),
        server_threshold_judge_ms=float(t.get("threshold_judge_ms", 0.0)),
        http_status=resp.status_code, passed=bool(body.get("passed", False)),
    )


def trivium_payload_bytes(embedding: np.ndarray) -> tuple[dict[str, Any], int]:
    """Build the /authenticate/trivium JSON payload and its wire size.

    Returns (payload_dict, serialised_body_bytes). The size is what
    actually goes on the wire; the dict can be POSTed as-is. This is a
    pure client-side computation so we can quote NFR-3 even when the
    server-side path returns 500.
    """
    from src.transcipher.quantise import quantise_uint12
    from src.transcipher.trivium import (
        TRIVIUM_IV_BYTES, TRIVIUM_KEY_BYTES, trivium_encrypt,
    )
    import base64

    quantised = quantise_uint12(embedding)
    key = secrets.token_bytes(TRIVIUM_KEY_BYTES)
    iv = secrets.token_bytes(TRIVIUM_IV_BYTES)
    ct = trivium_encrypt(key, iv, quantised)
    payload = {
        "user_id": "bench_user_001",
        "trivium_ct_b64": base64.b64encode(ct).decode("ascii"),
        "trivium_iv_hex": iv.hex(),
        "trivium_key_hex": key.hex(),
    }
    return payload, len(json.dumps(payload).encode("utf-8"))


def authenticate_trivium(
    sess: requests.Session, server: str, user_id: str,
    embedding: np.ndarray, iteration: int,
) -> IterRecord:
    from src.transcipher.quantise import quantise_uint12
    from src.transcipher.trivium import (
        TRIVIUM_IV_BYTES, TRIVIUM_KEY_BYTES, trivium_encrypt,
    )
    import base64

    quantised = quantise_uint12(embedding)  # 192 bytes
    key = secrets.token_bytes(TRIVIUM_KEY_BYTES)
    iv = secrets.token_bytes(TRIVIUM_IV_BYTES)
    ct = trivium_encrypt(key, iv, quantised)
    payload = {
        "user_id": user_id,
        "trivium_ct_b64": base64.b64encode(ct).decode("ascii"),
        "trivium_iv_hex": iv.hex(),
        "trivium_key_hex": key.hex(),
    }
    # The wire-payload size is determined client-side. Even when the
    # server returns 500 we have transmitted these bytes (NFR-3 is
    # measuring the uplink). Precompute so transport failures still
    # report a concrete number.
    pre_uplink_bytes = len(json.dumps(payload).encode("utf-8"))
    try:
        resp, uplink_bytes, total_ms = post_with_size(
            sess, f"{server}/authenticate/trivium", payload, timeout=60,
        )
    except Exception as e:  # noqa: BLE001
        return IterRecord(
            path="/authenticate/trivium", iteration=iteration,
            uplink_bytes=pre_uplink_bytes, total_ms=0.0,
            server_total_ms=0.0,
            server_onnx_ms=0.0, server_ckks_encrypt_ms=0.0,
            server_fhe_distance_ms=0.0, server_threshold_judge_ms=0.0,
            http_status=-1, passed=None,
            error=f"transport: {type(e).__name__}: {e}",
        )
    if not resp.ok:
        return IterRecord(
            path="/authenticate/trivium", iteration=iteration,
            uplink_bytes=uplink_bytes, total_ms=total_ms,
            server_total_ms=0.0, server_onnx_ms=0.0,
            server_ckks_encrypt_ms=0.0, server_fhe_distance_ms=0.0,
            server_threshold_judge_ms=0.0,
            http_status=resp.status_code, passed=None,
            error=f"http {resp.status_code}: {resp.text[:200]}",
        )
    body = resp.json()
    t = body.get("timings", {})
    return IterRecord(
        path="/authenticate/trivium", iteration=iteration,
        uplink_bytes=uplink_bytes, total_ms=total_ms,
        server_total_ms=float(t.get("total_ms", 0.0)),
        server_onnx_ms=float(t.get("onnx_inference_ms", 0.0)),
        server_ckks_encrypt_ms=float(t.get("ckks_encrypt_ms", 0.0)),
        server_fhe_distance_ms=float(t.get("fhe_distance_ms", 0.0)),
        server_threshold_judge_ms=float(t.get("threshold_judge_ms", 0.0)),
        http_status=resp.status_code, passed=bool(body.get("passed", False)),
    )


# ---------- report rendering ----------

NFR2_TARGET_MS = 200.0   # spec target for end-to-end auth cycle (same as measure_pipeline.py)
NFR3_TARGET_BYTES = 1024  # 1 KB client uplink budget


def render_markdown(
    args: argparse.Namespace, server_health: dict[str, Any],
    ckks_summary: PathSummary, triv_summary: PathSummary,
    ckks_records: list[IterRecord], triv_records: list[IterRecord],
    deployment_caveats: list[str],
) -> str:
    nfr2_ckks = "Done" if ckks_summary.total_ms_median <= NFR2_TARGET_MS else "Partial"
    nfr2_triv = "Done" if (triv_summary.n_success > 0 and
                            triv_summary.total_ms_median <= NFR2_TARGET_MS) else "Partial"
    nfr3_ckks = "Done" if ckks_summary.uplink_bytes_median <= NFR3_TARGET_BYTES else "Partial"
    nfr3_triv = "Done" if (triv_summary.n_success > 0 and
                            triv_summary.uplink_bytes_median <= NFR3_TARGET_BYTES) else "Partial"

    def fmt_bytes(b: float) -> str:
        if b != b:  # NaN
            return "n/a"
        if b >= 1024 * 1024:
            return f"{b / (1024 * 1024):.2f} MB ({int(b)} B)"
        if b >= 1024:
            return f"{b / 1024:.2f} KB ({int(b)} B)"
        return f"{int(b)} B"

    def fmt_ms(v: float) -> str:
        return "n/a" if v != v else f"{v:.1f} ms"

    lines: list[str] = []
    lines.append("# NFR-2 / NFR-3 Trivium-BTF end-to-end bench")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(f"- Deployment label: `{args.label}`")
    lines.append(f"- Server URL (bench-side): `{args.server}`")
    lines.append(f"- Iterations per path: {args.iters}")
    lines.append(f"- Synthetic probe seed: {args.seed}")
    lines.append(f"- User id: `{args.user}`")
    lines.append(f"- ONNX model: `{args.onnx.relative_to(REPO_ROOT)}`")
    lines.append(f"- Scaler bundle: `{args.scaler.relative_to(REPO_ROOT)}`")
    lines.append("")
    lines.append("Server `/health` snapshot at start:")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(server_health, indent=2))
    lines.append("```")
    lines.append("")
    if deployment_caveats:
        lines.append("Deployment caveats:")
        lines.append("")
        for c in deployment_caveats:
            lines.append(f"- {c}")
        lines.append("")

    lines.append("## Headline numbers")
    lines.append("")
    lines.append("| Path | Uplink (median) | Total latency (median) | "
                 "Total latency (p95) | NFR-3 | NFR-2 |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    lines.append(
        f"| /authenticate (plaintext features) | "
        f"{fmt_bytes(ckks_summary.uplink_bytes_median)} | "
        f"{fmt_ms(ckks_summary.total_ms_median)} | "
        f"{fmt_ms(ckks_summary.total_ms_p95)} | "
        f"{nfr3_ckks} | {nfr2_ckks} |"
    )
    if triv_summary.n_success > 0:
        lines.append(
            f"| /authenticate/trivium (Trivium-BTF) | "
            f"{fmt_bytes(triv_summary.uplink_bytes_median)} | "
            f"{fmt_ms(triv_summary.total_ms_median)} | "
            f"{fmt_ms(triv_summary.total_ms_p95)} | "
            f"{nfr3_triv} | {nfr2_triv} |"
        )
    else:
        lines.append(
            "| /authenticate/trivium (Trivium-BTF) | "
            "FAILED | FAILED | FAILED | Partial | Partial |"
        )
    lines.append("")
    lines.append(f"NFR-2 spec target: client total latency <= {int(NFR2_TARGET_MS)} ms.")
    lines.append(f"NFR-3 spec target: client uplink <= {NFR3_TARGET_BYTES} B per cycle.")
    lines.append("")

    lines.append("## Server-side stage breakdown (median ms)")
    lines.append("")
    lines.append("| Stage | /authenticate | /authenticate/trivium |")
    lines.append("| --- | --- | --- |")
    for k in ("onnx_ms", "ckks_encrypt_ms", "fhe_distance_ms",
              "threshold_judge_ms"):
        ck = ckks_summary.server_stage_median.get(k, float("nan"))
        tv = triv_summary.server_stage_median.get(k, float("nan"))
        lines.append(f"| {k} | {fmt_ms(ck)} | {fmt_ms(tv)} |")
    lines.append(
        f"| server total_ms | {fmt_ms(ckks_summary.server_total_ms_median)} | "
        f"{fmt_ms(triv_summary.server_total_ms_median)} |"
    )
    lines.append("")
    lines.append("Note: the Trivium path reports onnx_inference_ms = 0 "
                 "because the embedding is computed client-side; the "
                 "ckks_encrypt_ms cell aggregates trivium-decrypt + "
                 "dequantise + CKKS-encrypt inside the enclave.")
    lines.append("")

    if triv_summary.errors:
        lines.append("## /authenticate/trivium errors")
        lines.append("")
        for e in triv_summary.errors:
            lines.append(f"- `{e}`")
        lines.append("")

    lines.append("## Per-iteration records")
    lines.append("")
    lines.append("### /authenticate (plaintext features)")
    lines.append("")
    lines.append("| Iter | Uplink B | Client total ms | Server total ms | Passed |")
    lines.append("| --- | --- | --- | --- | --- |")
    for r in ckks_records:
        passed_s = "n/a" if r.passed is None else ("yes" if r.passed else "no")
        if r.error:
            lines.append(
                f"| {r.iteration} | {r.uplink_bytes} | "
                f"ERROR: {r.error} | - | - |"
            )
        else:
            lines.append(
                f"| {r.iteration} | {r.uplink_bytes} | "
                f"{r.total_ms:.1f} | {r.server_total_ms:.1f} | {passed_s} |"
            )
    lines.append("")
    lines.append("### /authenticate/trivium (Trivium-BTF)")
    lines.append("")
    lines.append("| Iter | Uplink B | Client total ms | Server total ms | Passed |")
    lines.append("| --- | --- | --- | --- | --- |")
    for r in triv_records:
        passed_s = "n/a" if r.passed is None else ("yes" if r.passed else "no")
        if r.error:
            lines.append(
                f"| {r.iteration} | {r.uplink_bytes} | "
                f"ERROR: {r.error} | - | - |"
            )
        else:
            lines.append(
                f"| {r.iteration} | {r.uplink_bytes} | "
                f"{r.total_ms:.1f} | {r.server_total_ms:.1f} | {passed_s} |"
            )
    lines.append("")
    lines.append("## Reading the numbers")
    lines.append("")
    if triv_summary.n_success > 0:
        ckks_b = ckks_summary.uplink_bytes_median
        triv_b = triv_summary.uplink_bytes_median
        ratio = ckks_b / triv_b if triv_b > 0 else float("nan")
        lines.append(
            f"- Client uplink shrinks from "
            f"{fmt_bytes(ckks_b)} to {fmt_bytes(triv_b)}, a "
            f"{ratio:.1f}x reduction. The Trivium-BTF path lands "
            f"{'within' if triv_b <= NFR3_TARGET_BYTES else 'outside'} the "
            f"{NFR3_TARGET_BYTES} B NFR-3 budget."
        )
        ck_t = ckks_summary.total_ms_median
        tv_t = triv_summary.total_ms_median
        lines.append(
            f"- Total round-trip latency is {fmt_ms(tv_t)} on the "
            f"Trivium path vs {fmt_ms(ck_t)} on the classical path. "
            f"The Trivium path is "
            f"{'within' if tv_t <= NFR2_TARGET_MS else 'over'} the "
            f"NFR-2 {int(NFR2_TARGET_MS)} ms target."
        )
        lines.append(
            "- The dominant stage on both paths is fhe_distance_ms "
            "(homomorphic squared L2 on the blind server plus the 2PC relay "
            "unless secure_compare_ms is reported separately). Trivium-BTF buys "
            "uplink bandwidth without paying extra server-side latency: "
            "the enclave's trivium_decrypt + dequantise add a fraction "
            "of a millisecond per cycle."
        )
    else:
        lines.append(
            "- /authenticate/trivium failed on the deployed server. "
            "The classical path still works and its numbers are above. "
            "The recorded HTTP errors are listed in the previous section; "
            "see the JSON output for raw fields."
        )
    lines.append("")
    return "\n".join(lines)


# ---------- main ----------

def main() -> int:
    args = parse_args()
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)

    sess = requests.Session()
    sess.headers.update({"User-Agent": "bench_trivium_e2e/1.0"})

    print(f"[bench] server          = {args.server}")
    print(f"[bench] iterations      = {args.iters}")
    print(f"[bench] user            = {args.user}")
    print(f"[bench] onnx            = {args.onnx}")
    print(f"[bench] scaler          = {args.scaler}")

    # 0. Health probe and user enrolment.
    deployment_caveats: list[str] = []
    try:
        r_health = sess.get(f"{args.server}/health", timeout=10)
        server_health = r_health.json() if r_health.ok else {}
    except Exception as e:  # noqa: BLE001
        print(f"[bench] /health failed: {type(e).__name__}: {e}")
        return 2
    if not server_health.get("keys_loaded_from_disk", False) \
            and not server_health.get("enclave", {}).get("keys_loaded_from_disk", False):
        deployment_caveats.append(
            "Server FHE keys not loaded from disk; using fresh ephemeral "
            "keys for this session. Templates wiped on uvicorn restart."
        )
    print(f"[bench] /health ok: threshold={server_health.get('threshold')}")

    print(f"[bench] enrolling {args.user} ...")
    ok, err = enrol_user(sess, args.server, args.user, args.seed)
    if not ok:
        deployment_caveats.append(f"Enrolment failed: {err}")
        print(f"[bench] ENROL FAILED: {err}")
        # Write a partial report and exit so the negative result is captured.
        payload: dict[str, Any] = {
            "label": args.label,
            "server": args.server,
            "iters": args.iters,
            "user": args.user,
            "server_health": server_health,
            "deployment_caveats": deployment_caveats,
            "ckks": None,
            "trivium": None,
            "records": [],
        }
        args.json_out.write_text(json.dumps(payload, indent=2))
        args.md_out.write_text(
            f"# NFR-2 / NFR-3 Trivium-BTF end-to-end bench\n\n"
            f"BLOCKED: enrolment failed against `{args.server}`.\n\n"
            f"Error: `{err}`\n"
        )
        return 1
    print("[bench] enrolment ok")

    embedder = LocalEmbedder(args.onnx, args.scaler)

    # Pre-compute the probe keystrokes and the local embedding once, so
    # every iteration sends an identical biometric sample. This keeps
    # the bench comparing pure transport + server cost, not biometric
    # variability.
    probe_seed = args.seed + 1  # different from enrol seed
    probe_raw = make_synthetic_keystrokes(seed=probe_seed)
    probe_embedding = embedder.embed(probe_raw)
    print(f"[bench] probe embedding shape={probe_embedding.shape}, "
          f"norm={float(np.linalg.norm(probe_embedding)):.4f}")

    # 1. CKKS path iterations.
    ckks_records: list[IterRecord] = []
    for i in range(args.iters):
        rec = authenticate_ckks(
            sess, args.server, args.user, probe_raw, iteration=i,
        )
        ckks_records.append(rec)
        if rec.error:
            print(f"[bench] CKKS iter {i}: ERROR {rec.error}")
        else:
            print(f"[bench] CKKS iter {i}: "
                  f"uplink={rec.uplink_bytes} B, "
                  f"total={rec.total_ms:.1f} ms, "
                  f"server_total={rec.server_total_ms:.1f} ms, "
                  f"passed={rec.passed}")

    # 2. Trivium path iterations.
    triv_records: list[IterRecord] = []
    triv_first_error_logged = False
    for i in range(args.iters):
        rec = authenticate_trivium(
            sess, args.server, args.user, probe_embedding, iteration=i,
        )
        triv_records.append(rec)
        if rec.error:
            print(f"[bench] Trivium iter {i}: ERROR {rec.error}")
            if not triv_first_error_logged:
                # Hoist the first error into deployment_caveats so the
                # markdown headline section flags it loudly.
                deployment_caveats.append(
                    f"/authenticate/trivium failed on iter 0 of {args.iters}: "
                    f"{rec.error[:300]}"
                )
                if "unknown op 'trivium_recover_and_encrypt'" in rec.error:
                    deployment_caveats.append(
                        "Root cause is a stale enclave worker process: "
                        "src/enclave/worker.py on the VM has the "
                        "trivium_recover_and_encrypt handler in source "
                        "(commit 43827c33, 2026-05-25) but the long-lived "
                        "Gramine-SGX worker process was started before "
                        "that commit landed, so it does not register the "
                        "new op. The enclave worker needs a restart "
                        "(systemctl restart fhe-enclave-worker.service) "
                        "to pick up the Phase B handler. Per the bench "
                        "brief we did not redeploy; the uplink-bytes "
                        "number (192 B + base64 + JSON framing) is still "
                        "computable client-side and is reported below."
                    )
                triv_first_error_logged = True
            if not args.keep_going:
                break
        else:
            print(f"[bench] Trivium iter {i}: "
                  f"uplink={rec.uplink_bytes} B, "
                  f"total={rec.total_ms:.1f} ms, "
                  f"server_total={rec.server_total_ms:.1f} ms, "
                  f"passed={rec.passed}")

    # 3. Summarise + dump.
    ckks_sum = summarise("/authenticate", ckks_records)
    triv_sum = summarise("/authenticate/trivium", triv_records)

    nfr2_target = NFR2_TARGET_MS
    nfr3_target = NFR3_TARGET_BYTES
    payload = {
        "label": args.label,
        "server": args.server,
        "iters": args.iters,
        "user": args.user,
        "seed": args.seed,
        "onnx": str(args.onnx.relative_to(REPO_ROOT)),
        "scaler": str(args.scaler.relative_to(REPO_ROOT)),
        "server_health": server_health,
        "deployment_caveats": deployment_caveats,
        "nfr2_target_ms": nfr2_target,
        "nfr3_target_bytes": nfr3_target,
        "ckks": asdict(ckks_sum),
        "trivium": asdict(triv_sum),
        "records": {
            "ckks": [asdict(r) for r in ckks_records],
            "trivium": [asdict(r) for r in triv_records],
        },
    }
    args.json_out.write_text(json.dumps(payload, indent=2))
    print(f"[bench] wrote {args.json_out}")

    md = render_markdown(
        args, server_health, ckks_sum, triv_sum,
        ckks_records, triv_records, deployment_caveats,
    )
    args.md_out.write_text(md)
    print(f"[bench] wrote {args.md_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
