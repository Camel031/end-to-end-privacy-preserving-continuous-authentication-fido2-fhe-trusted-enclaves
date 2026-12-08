"""STAGE2 Step 1 GATE: reproduce the HMOG four-modal equal-weight test EER
through the actual host MobileBiometricEngine built from configs/deploy_hmog.yaml.

Protocol mirrors scripts/bbmas_tablet_4modal_eer.py --dataset hmog --split test:
  - load_hmog with the keystroke config's data params (index-aligned paired
    session lists across keystroke/touch/accel/gyro);
  - test users from docs/eval/hmog_splits.json filtered to users present in
    all four modalities;
  - per-session drop: skip a paired session index k for a user if any modality
    fails to yield >=1 window; keep only users with >= enrol_size+1 usable
    sessions in all modalities;
  - enrol the first enrol_size (=3) usable sessions through engine.enroll,
    genuine = engine.authenticate on sessions k>=3, impostor =
    engine.authenticate on every usable session of every other user;
  - EER via src.eval.metrics.compute_eer.

The only intentional divergence from the reference is template construction:
engine.enroll keeps a running mean renormalised after every fold, whereas the
reference builds normalize(mean(fused_1..3)). These coincide only when the
enrol fused vectors are identical, so a small direction perturbation is
expected; the GATE is "within noise of 2.94%", not a byte match. The engine
also uses the DEPLOYED scaler.pkl bundles, while the reference refits a scaler
from the train split (deployed bundles have training parity <=1.5e-7).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from src.data.hmog_loader import load_hmog
from src.data.dataset_split import load_split_index
from src.data.window_sampler import make_windows
from src.eval.metrics import compute_eer
from src.server.mobile_engine import MobileBiometricEngine

_MODALITIES = ("keystroke", "touch", "accel", "gyro")
_ENROL_SIZE = 3


def _session_yields_windows(arr: np.ndarray, state) -> bool:
    """Replicate the reference per-session validity check using the engine's
    own windowing knobs (from the deployed scaler bundle)."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != state.num_features:
        return False
    wins = make_windows(a, state.sequence_length, state.stride, state.pad_remainder)
    return bool(wins)


def main() -> None:
    cfg = yaml.safe_load(Path("configs/deploy_hmog.yaml").read_text())
    mobile_cfg = cfg["enclave"]["mobile"]

    engine = MobileBiometricEngine.from_mobile_config(
        mobile_cfg, device="cpu", threshold=float(mobile_cfg["threshold"]),
    )
    print(f"engine.modalities = {engine.modalities}")
    print(f"engine.fused_dim  = {engine.fused_dim}")
    print(f"engine.weights    = {engine.weights}")
    print(f"engine.threshold  = {engine.threshold}")
    assert engine.modalities == list(_MODALITIES), engine.modalities
    assert engine.fused_dim == 512, engine.fused_dim
    assert all(abs(w - 0.25) < 1e-12 for w in engine.weights.values()), engine.weights
    assert abs(engine.threshold - 0.3078023570731869) < 1e-15, engine.threshold

    # Load HMOG exactly as the reference (params from hmog_keystroke.yaml data block).
    kcfg = yaml.safe_load(Path("configs/hmog_keystroke.yaml").read_text())["data"]
    root = Path(kcfg["bbmas_root_dir"])
    ks_all, touch_all, accel_all, gyro_all = load_hmog(
        root,
        n_sessions_per_user=kcfg.get("bbmas_n_sessions", 24),
        min_events_per_session=kcfg.get("bbmas_min_events", 16),
        task_filter=kcfg.get("hmog_task_filter", "writing"),
        touch_source=kcfg.get("hmog_touch_source", "TouchEvent"),
        imu_decimate=kcfg.get("hmog_imu_decimate", 4),
        min_imu_events=kcfg.get("hmog_min_imu_events", 200),
    )
    sessions = {
        "keystroke": ks_all, "touch": touch_all, "accel": accel_all, "gyro": gyro_all,
    }

    split_idx = load_split_index(Path("docs/eval/hmog_splits.json"))
    test_users = [
        u for u in split_idx["test"]
        if all(u in sessions[m] for m in _MODALITIES)
    ]
    print(f"test users (present in all 4 modalities): {len(test_users)}")

    # Engine windowing states (private, used only to replicate the drop logic).
    states = engine._states  # noqa: SLF001

    # Build the usable paired-session list per user (same drop rule as reference).
    usable: dict[str, list[dict[str, np.ndarray]]] = {}
    for u in test_users:
        n_sess = min(len(sessions[m][u]) for m in _MODALITIES)
        keep: list[dict[str, np.ndarray]] = []
        for k in range(n_sess):
            feats = {m: sessions[m][u][k] for m in _MODALITIES}
            if all(_session_yields_windows(feats[m], states[m]) for m in _MODALITIES):
                keep.append(feats)
        if len(keep) >= _ENROL_SIZE + 1:
            usable[u] = keep
    users = sorted(usable.keys())
    print(f"users with >= {_ENROL_SIZE + 1} usable all-modality sessions: {len(users)}")

    # Enrol the first enrol_size usable sessions of each qualifying user.
    for u in users:
        for k in range(_ENROL_SIZE):
            engine.enroll(u, usable[u][k])

    genuine: list[float] = []
    impostor: list[float] = []
    for u in users:
        # Genuine: remaining sessions of the target.
        for k in range(_ENROL_SIZE, len(usable[u])):
            genuine.append(float(engine.authenticate(u, usable[u][k])["score"]))
        # Impostor: every usable session of every OTHER user.
        for v in users:
            if v == u:
                continue
            for feats in usable[v]:
                impostor.append(float(engine.authenticate(u, feats)["score"]))

    g = np.asarray(genuine)
    i = np.asarray(impostor)
    eer, thr = compute_eer(g, i)
    print(f"\nn_genuine = {len(g)}  n_impostor = {len(i)}")
    print(f"HOST-ENGINE four-modal equal-weight test EER = {eer * 100:.4f}%")
    print(f"engine-measured EER threshold = {thr:.6f}  "
          f"(pinned val threshold = {engine.threshold:.6f}; "
          f"test-JSON report threshold = 0.331126)")
    print(f"reference target (hmog_4modal_eer_test.json equal_0.25) = 2.9405%")
    print(f"delta vs reference = {eer * 100 - 2.9404761904761907:+.4f} pp")


if __name__ == "__main__":
    main()
