"""FHE-path replay: run held-out HMOG probes through the LIVE deployment and
measure agreement with the host-process baseline.

The held-out EER is computed on the plaintext host pipeline. This script checks
that the protected path (FHE + transcipher + 2PC) gives the same verdicts, so
the accuracy claim does not rest only on an embedding-equivalence argument.

Design (see the enroll-semantics note below):
  The deployed enclave enrols ONE session per user (push_template_bytes
  overwrites, no running mean), whereas scripts/verify_deploy_hmog_host.py
  builds a 3-session running-mean template. To compare the FHE path and NOT a
  template-construction difference, we enrol the SAME single session on both
  sides (--enrol-size 1 by default). The claim we measure is therefore:
  "at the deployed operating point (tau=0.3078), for the same enrolment and the
  same probes, the protected FHE+transcipher+2PC verdict agrees with the
  host-process verdict on X of N probes", plus the per-probe squared-distance
  gap |Dist^2_host - Dist^2_deployed| from the demo endpoint.

For each probe we record:
  - host_d2       = host MobileBiometricEngine fused distance^2
  - deployed_d2   = /authenticate/mobile/demo distance_squared (real distance)
  - host_verdict  = [host_d2 <= tau^2]
  - demo_verdict  = demo endpoint accepted/verdict
  - prot_verdict  = /authenticate/mobile verdict-only production path verdict
Agreement is reported for host_verdict vs prot_verdict (the headline) and vs
demo_verdict, plus the distance-gap distribution and any disagreeing probes
with their distance-to-threshold margin (disagreements are expected only within
+/- the quantisation/ONNX epsilon of the boundary).

Usage:
  python scripts/replay_fhe_path_hmog.py \
      --server http://127.0.0.1:8000 \
      --max-impostor-per-user 4 --out docs/eval/fhe_path_replay_hmog.json
Run with no --max-impostor-per-user for the full 75 genuine + 1680 impostor set
(~1755 probes; at ~1.5 s/cycle x2 calls this is ~1.5 h -- start with sampling).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import requests
import yaml

from src.data.hmog_loader import load_hmog
from src.data.dataset_split import load_split_index
from src.data.window_sampler import make_windows
from src.server.mobile_engine import MobileBiometricEngine

_MODALITIES = ("keystroke", "touch", "accel", "gyro")
_REQ_FIELD = {
    "keystroke": "keystroke_features",
    "touch": "touch_features",
    "accel": "accel_features",
    "gyro": "gyro_features",
}


def _session_yields_windows(arr, state) -> bool:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != state.num_features:
        return False
    return bool(make_windows(a, state.sequence_length, state.stride, state.pad_remainder))


def _payload(feats: dict[str, np.ndarray], user_id: str) -> dict:
    body = {"user_id": user_id}
    for m in _MODALITIES:
        body[_REQ_FIELD[m]] = np.asarray(feats[m], dtype=np.float32).tolist()
    return body


def _truncate(feats: dict[str, np.ndarray], states, n_windows: int) -> dict[str, np.ndarray]:
    """Per-cycle mode: keep only enough leading events per modality to yield
    n_windows encoder windows, so the enclave never batches a whole session
    (which OOMs its ONNX arena). host + deploy get the identical truncated
    input, so the verdict comparison is unaffected."""
    out: dict[str, np.ndarray] = {}
    for m in _MODALITIES:
        st = states[m]
        keep = st.sequence_length + max(0, n_windows - 1) * st.stride
        out[m] = np.asarray(feats[m], dtype=np.float32)[:keep]
    return out


def _verdict_of(resp: dict) -> bool | None:
    for k in ("verdict", "accepted", "passed"):
        if k in resp and resp[k] is not None:
            return bool(resp[k])
    return None


def _d2_of(resp: dict) -> float | None:
    for k in ("distance_squared", "distance2", "dist_squared"):
        if k in resp and resp[k] is not None:
            return float(resp[k])
    if resp.get("distance") is not None:
        return float(resp["distance"]) ** 2
    return None


def _wait_enclave_ready(sess, S: str, max_wait: float = 360.0, poll: float = 10.0) -> bool:
    """Block until /health shows the enclave worker serving again.

    Under sustained load the SGX enclave can exhaust its heap (GMP/CKKS),
    abort, and get restarted by systemd (~4 min cold boot). During that
    window enclave-backed endpoints 500 with a connection error. Poll
    /health until 'enclave_error' clears (or time out)."""
    deadline = time.time() + max_wait
    while time.time() < deadline:
        try:
            h = sess.get(f"{S}/health", timeout=20).json()
            if h.get("status") == "ok" and not h.get("enclave_error"):
                return True
        except Exception:
            pass
        time.sleep(poll)
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--enrol-size", type=int, default=1)
    ap.add_argument("--cycle-windows", type=int, default=1,
                    help="per-cycle mode: events kept per modality yield this many "
                         "encoder windows (1 = one authentication cycle). 0 = full session.")
    ap.add_argument("--max-impostor-per-user", type=int, default=None)
    ap.add_argument("--limit-users", type=int, default=None)
    ap.add_argument("--reset-trust", action="store_true",
                    help="POST /trust/{user}/reset before each protected "
                         "/authenticate/mobile call so FR-8 lockout never suppresses a "
                         "verdict (full-run mode). Does NOT change the per-probe verdict "
                         "(that is set by the FHE distance vs tau); it only removes the "
                         "orthogonal availability lockout that would otherwise drop "
                         "prot verdicts to null after 5 consecutive impostor rejects.")
    ap.add_argument("--resume", action="store_true",
                    help="Load {out}.partial and skip target users already present, "
                         "appending the remaining users (survives OOM restarts / pauses).")
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--dry-host-only", action="store_true",
                    help="skip all HTTP; run only the host baseline (offline sanity check)")
    ap.add_argument("--out", default="docs/eval/fhe_path_replay_hmog.json")
    args = ap.parse_args()

    S = args.server.rstrip("/")
    sess = requests.Session()

    if args.dry_host_only:
        mrenclave = "DRY-HOST-ONLY"
        print("DRY-HOST-ONLY: no server calls; host baseline only")
    else:
        health = sess.get(f"{S}/health", timeout=20).json()
        mrenclave = health.get("mrenclave") or health.get("MRENCLAVE") or "unknown"
        print(f"server {S} health={health.get('status')} mrenclave={mrenclave}")

    cfg = yaml.safe_load(Path("configs/deploy_hmog.yaml").read_text())["enclave"]["mobile"]
    tau = float(cfg["threshold"])
    tau2 = tau * tau
    engine = MobileBiometricEngine.from_mobile_config(cfg, device="cpu", threshold=tau)
    assert engine.modalities == list(_MODALITIES)
    assert abs(engine.threshold - 0.3078023570731869) < 1e-12

    kcfg = yaml.safe_load(Path("configs/hmog_keystroke.yaml").read_text())["data"]
    root = Path(kcfg["bbmas_root_dir"])
    ks, to, ac, gy = load_hmog(
        root,
        n_sessions_per_user=kcfg.get("bbmas_n_sessions", 24),
        min_events_per_session=kcfg.get("bbmas_min_events", 16),
        task_filter=kcfg.get("hmog_task_filter", "writing"),
        touch_source=kcfg.get("hmog_touch_source", "TouchEvent"),
        imu_decimate=kcfg.get("hmog_imu_decimate", 4),
        min_imu_events=kcfg.get("hmog_min_imu_events", 200),
    )
    sessions = {"keystroke": ks, "touch": to, "accel": ac, "gyro": gy}
    split_idx = load_split_index(Path("docs/eval/hmog_splits.json"))
    test_users = [u for u in split_idx["test"] if all(u in sessions[m] for m in _MODALITIES)]
    states = engine._states  # noqa: SLF001

    usable: dict[str, list[dict]] = {}
    for u in test_users:
        n_sess = min(len(sessions[m][u]) for m in _MODALITIES)
        keep = []
        for k in range(n_sess):
            feats = {m: sessions[m][u][k] for m in _MODALITIES}
            if all(_session_yields_windows(feats[m], states[m]) for m in _MODALITIES):
                keep.append(feats)
        if len(keep) >= args.enrol_size + 1:
            usable[u] = keep
    users = sorted(usable.keys())
    if args.limit_users:
        users = users[: args.limit_users]
    print(f"users usable: {len(users)}  enrol_size={args.enrol_size}")

    records: list[dict] = []
    done_targets: set[str] = set()
    if args.resume:
        pf = Path(args.out + ".partial")
        if pf.exists():
            try:
                loaded = json.loads(pf.read_text())
                # Only treat a user as done if it produced real (non-null) prot
                # verdicts. A user that came back all-null (enclave OOM/desync
                # mid-run) is dropped so it re-runs against a recovered enclave.
                good = {r["target"] for r in loaded if r.get("prot_verdict") is not None}
                records = [r for r in loaded if r["target"] in good]
                done_targets = set(good)
                dropped = sorted({r["target"] for r in loaded} - good)
                print(f"resume: loaded {len(loaded)} records; keeping "
                      f"{len(done_targets)} good users {sorted(done_targets)}; "
                      f"dropping null users {dropped}")
            except Exception as e:
                print(f"resume: could not load partial ({e}); starting fresh")
                records = []
    rng = np.random.default_rng(42)

    for ui, u in enumerate(users):
        if u in done_targets:
            print(f"  [{ui+1}/{len(users)}] {u}: SKIP (already in partial)")
            continue
        # Enrol the SAME single (or enrol_size) session(s) on host + deployment.
        if not args.dry_host_only:
            try:
                sess.delete(f"{S}/users/{u}", timeout=20)
            except Exception:
                pass
        if hasattr(engine, "reset"):
            engine.reset()
        cw = args.cycle_windows
        enrolled_ok = True
        for k in range(args.enrol_size):
            efeats = _truncate(usable[u][k], states, cw) if cw else usable[u][k]
            engine.enroll(u, efeats)
            if args.dry_host_only:
                continue
            ok = False
            for attempt in range(4):
                try:
                    r = sess.post(f"{S}/enroll/mobile", json=_payload(efeats, u),
                                  timeout=args.timeout)
                    if r.status_code < 300:
                        ok = True
                        break
                    print(f"  [{u}] enroll HTTP {r.status_code} (try {attempt+1}): {r.text[:120]}")
                except Exception as e:
                    print(f"  [{u}] enroll {type(e).__name__} (try {attempt+1}): {str(e)[:120]}")
                # enclave may be rebooting after an OOM; wait for it, then retry
                _wait_enclave_ready(sess, S)
            if not ok:
                enrolled_ok = False
                break
        if not args.dry_host_only and not enrolled_ok:
            print(f"  [{u}] enroll failed after retries; SKIPPING user")
            continue

        # Probe list: genuine = target sessions k>=enrol_size; impostor = other users' sessions.
        probes = [("genuine", u, feats) for feats in usable[u][args.enrol_size:]]
        imp = [(v, feats) for v in users if v != u for feats in usable[v]]
        if args.max_impostor_per_user is not None and len(imp) > args.max_impostor_per_user:
            sel = rng.choice(len(imp), size=args.max_impostor_per_user, replace=False)
            imp = [imp[j] for j in sel]
        probes += [("impostor", v, feats) for (v, feats) in imp]

        for kind, src, feats in probes:
            pfeats = _truncate(feats, states, cw) if cw else feats
            host_d2 = float(engine.authenticate(u, pfeats)["score"]) ** 2
            rec = {
                "kind": kind, "target": u, "probe_src": src,
                "host_d2": host_d2,
                "deployed_d2": None,
                "host_verdict": bool(host_d2 <= tau2),
                "demo_verdict": None,
                "prot_verdict": None,
                "host_margin": host_d2 - tau2,
                "error": None,
            }
            if not args.dry_host_only:
                payload = _payload(pfeats, u)
                for attempt in range(2):
                    try:
                        demo = sess.post(f"{S}/authenticate/mobile/demo", json=payload,
                                         timeout=args.timeout).json()
                        if args.reset_trust:
                            try:
                                sess.post(f"{S}/trust/{u}/reset", timeout=20)
                            except Exception:
                                pass
                        prot = sess.post(f"{S}/authenticate/mobile", json=payload,
                                         timeout=args.timeout).json()
                        rec["deployed_d2"] = _d2_of(demo)
                        rec["demo_verdict"] = _verdict_of(demo)
                        rec["prot_verdict"] = _verdict_of(prot)
                        rec["error"] = None
                        if rec["prot_verdict"] is not None:
                            break
                        # null verdict: enclave may be rebooting; wait once, retry
                        if attempt == 0 and _wait_enclave_ready(sess, S):
                            continue
                        break
                    except Exception as e:
                        rec["error"] = f"{type(e).__name__}: {str(e)[:120]}"
                        if attempt == 0:
                            _wait_enclave_ready(sess, S)
                            continue
                        break
            records.append(rec)
        print(f"  [{ui+1}/{len(users)}] {u}: {len(probes)} probes done "
              f"(total {len(records)})")
        try:  # checkpoint after each user so a mid-run crash keeps progress
            Path(args.out + ".partial").write_text(json.dumps(records))
        except Exception:
            pass

    # Aggregate.
    def agree(a, b):
        return [r for r in records if r[a] is not None and r[b] is not None and r[a] == r[b]]

    n_err = sum(1 for r in records if r.get("error"))
    records_ok = [r for r in records if not r.get("error")]
    n = len(records_ok)
    gen = [r for r in records_ok if r["kind"] == "genuine"]
    imp_r = [r for r in records_ok if r["kind"] == "impostor"]
    host_frr = (sum(1 for r in gen if not r["host_verdict"]) / len(gen)) if gen else None
    host_far = (sum(1 for r in imp_r if r["host_verdict"]) / len(imp_r)) if imp_r else None
    prot_ok = [r for r in records_ok if r["prot_verdict"] is not None and r["host_verdict"] == r["prot_verdict"]]
    demo_ok = [r for r in records_ok if r["demo_verdict"] is not None and r["host_verdict"] == r["demo_verdict"]]
    n_prot = sum(1 for r in records_ok if r["prot_verdict"] is not None)
    d2gaps = [abs(r["host_d2"] - r["deployed_d2"]) for r in records_ok if r["deployed_d2"] is not None]
    disagree = [r for r in records_ok
                if r["prot_verdict"] is not None and r["host_verdict"] != r["prot_verdict"]]

    summary = {
        "server": S, "mrenclave": mrenclave, "enrol_size": args.enrol_size,
        "cycle_windows": args.cycle_windows, "reset_trust": args.reset_trust,
        "tau": tau, "tau_squared": tau2,
        "n_probes": n, "n_errors": n_err,
        "n_prot_verdicts": n_prot,
        "n_genuine": len(gen),
        "n_impostor": len(imp_r),
        "host_frr_at_tau": host_frr,
        "host_far_at_tau": host_far,
        "verdict_agreement_prot": (len(prot_ok) / n_prot) if n_prot else None,
        "verdict_agreement_demo": (len(demo_ok) / n) if n else None,
        "n_disagree_prot": len(disagree),
        "d2_gap_max": max(d2gaps) if d2gaps else None,
        "d2_gap_mean": (sum(d2gaps) / len(d2gaps)) if d2gaps else None,
        "d2_gap_p95": float(np.percentile(d2gaps, 95)) if d2gaps else None,
        "disagreements": [
            {"target": r["target"], "src": r["probe_src"], "kind": r["kind"],
             "host_d2": r["host_d2"], "deployed_d2": r["deployed_d2"],
             "host_margin": r["host_margin"]}
            for r in disagree
        ],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "records": records}, indent=1))

    print("\n===== FHE-PATH REPLAY SUMMARY =====")
    for k, v in summary.items():
        if k != "disagreements":
            print(f"  {k}: {v}")
    if disagree:
        print(f"  disagreeing probes (host vs prot): {len(disagree)}")
        for r in summary["disagreements"][:10]:
            print(f"    {r['kind']} {r['target']}<-{r['src']} "
                  f"host_d2={r['host_d2']:.6g} deployed_d2={r['deployed_d2']} "
                  f"margin={r['host_margin']:+.3g}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
