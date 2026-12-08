"""Quick throughput sweep on the live deploy (blind server = D2s_v3, 2 vCPU).
Multi-user so a per-user lock does not serialise it. probe==enrol so auths pass
(no FR-8 lockout). Reports sustained matches/s at concurrency 1/2/4/8."""
import concurrent.futures, time, sys
import numpy as np, requests
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

SERVER = "http://127.0.0.1:8000"
USERS = [f"thr_user_{i}" for i in range(4)]

def mk(seed):
    rng = np.random.default_rng(seed)
    k = np.empty((16, 5), dtype=np.float32)
    k[:, 0] = rng.uniform(0.05, 0.25, 16); k[:, 1] = rng.uniform(-0.1, 0.2, 16)
    k[:, 2] = k[:, 0] + k[:, 1]; k[:, 3] = k[:, 2] + 0.01
    k[:, 4] = rng.integers(0, 95, 16).astype(np.float32)
    return k.tolist()

s = requests.Session()
for u in USERS:
    try: s.delete(f"{SERVER}/users/{u}", timeout=10)
    except Exception: pass
    r = s.post(f"{SERVER}/enroll", json={"user_id": u, "keystrokes": mk(42)}, timeout=60)
    print("enroll", u, r.status_code)

PROBE = mk(42)  # same as enrol -> passes -> trust stays high

def one(u):
    t0 = time.perf_counter()
    r = requests.post(f"{SERVER}/authenticate", json={"user_id": u, "keystrokes": PROBE}, timeout=90)
    return r.status_code, (time.perf_counter() - t0) * 1000.0

for u in USERS: one(u)  # warmup

print("=== throughput sweep ===")
for C in [1, 2, 4, 8]:
    N = C * 8
    reqs = [USERS[i % len(USERS)] for i in range(N)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=C) as ex:
        res = list(ex.map(one, reqs))
    dt = time.perf_counter() - t0
    ok = sum(1 for c, _ in res if c == 200)
    lat = sorted(l for c, l in res if c == 200)
    med = lat[len(lat) // 2] if lat else float("nan")
    print(f"concurrency={C}: {ok}/{N} ok, wall={dt:.2f}s, "
          f"throughput={ok/dt:.2f} matches/s, median_lat={med:.0f} ms")

for u in USERS:
    try: s.delete(f"{SERVER}/users/{u}", timeout=10)
    except Exception: pass
print("cleanup done")
