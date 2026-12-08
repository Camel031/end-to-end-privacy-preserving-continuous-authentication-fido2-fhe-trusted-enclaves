"""Measure the split latency stages incl. the new secure_compare_ms (2PC relay)
on the live /authenticate keystroke path. probe==enrol so auths pass (no lockout)."""
import statistics, requests, numpy as np
SERVER = "http://127.0.0.1:8000"; U = "relay_measure_user"

def mk(seed):
    rng = np.random.default_rng(seed); k = np.empty((16, 5), dtype=np.float32)
    k[:, 0] = rng.uniform(0.05, 0.25, 16); k[:, 1] = rng.uniform(-0.1, 0.2, 16)
    k[:, 2] = k[:, 0] + k[:, 1]; k[:, 3] = k[:, 2] + 0.01
    k[:, 4] = rng.integers(0, 95, 16).astype(np.float32)
    return k.tolist()

s = requests.Session()
try: s.delete(f"{SERVER}/users/{U}", timeout=10)
except Exception: pass
print("enroll:", s.post(f"{SERVER}/enroll", json={"user_id": U, "keystrokes": mk(42)}, timeout=60).status_code)
PROBE = mk(42)

def one():
    r = s.post(f"{SERVER}/authenticate", json={"user_id": U, "keystrokes": PROBE}, timeout=90)
    return r.json().get("timings", {})

one(); one()  # warmup
keys = ["onnx_inference_ms", "ckks_encrypt_ms", "fhe_distance_ms",
        "secure_compare_ms", "threshold_judge_ms", "total_ms"]
cols = {k: [] for k in keys}
for _ in range(30):
    t = one()
    for k in keys: cols[k].append(float(t.get(k, 0.0)))
print("=== split timings (median / p95 over 30) ===")
for k in keys:
    v = sorted(cols[k])
    print(f"{k}: median={statistics.median(v):.1f} ms  p95={v[int(0.95*(len(v)-1))]:.1f} ms")
try: s.delete(f"{SERVER}/users/{U}", timeout=10)
except Exception: pass
print("cleanup done")
