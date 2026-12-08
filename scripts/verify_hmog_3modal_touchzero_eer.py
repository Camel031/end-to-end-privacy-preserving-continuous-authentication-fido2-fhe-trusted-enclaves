"""Reproduce the touch-zeroed 3-modal (drop_touch) EER AND the 4-modal EER on the
HMOG TEST split through the actual host MobileBiometricEngine.

This validates the dual-template fallback's operating point: the touch-zeroed
equal-weight fusion is geometrically identical to drop_touch after L2 renorm, so
the 3-modal route should reproduce the drop_touch test EER (~6.67%,
docs/eval/hmog_4modal_eer_test.json). The 4-modal route reproduces ~2.94% (the
existing scripts/verify_deploy_hmog_host.py gate), recomputed here so both
numbers come from one run over the identical usable-session set.

Protocol mirrors scripts/verify_deploy_hmog_host.py exactly (same load_hmog
params, same test users, same per-session drop rule, same enrol_size=3). The
only addition: each user gets a SECOND template built with
``zero_modalities=['touch']`` (touch block zeroed, renormalised), and every
genuine/impostor probe is scored against BOTH templates -- the 4-modal probe for
the 4-modal template, the touch-zeroed probe for the 3-modal template. EER via
src.eval.metrics.compute_eer.

All CPU, no SGX. Needs the HMOG dataset + the four hmog_*_s0 checkpoints/scalers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from src.data.dataset_split import load_split_index
from src.data.hmog_loader import load_hmog
from src.data.window_sampler import make_windows
from src.eval.metrics import compute_eer
from src.server.mobile_engine import MobileBiometricEngine

_MODALITIES = ("keystroke", "touch", "accel", "gyro")
_ENROL_SIZE = 3
_ZERO = ["touch"]
# Reference test-split operating points (docs/eval/hmog_4modal_eer_test.json).
_REF_4MODAL = 2.9404761904761907
_REF_3MODAL = 6.666666666666667


def _session_yields_windows(arr: np.ndarray, state) -> bool:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != state.num_features:
        return False
    return bool(make_windows(a, state.sequence_length, state.stride, state.pad_remainder))


def main() -> None:
    cfg = yaml.safe_load(Path("configs/deploy_hmog.yaml").read_text())
    mobile_cfg = cfg["enclave"]["mobile"]

    engine = MobileBiometricEngine.from_mobile_config(
        mobile_cfg, device="cpu", threshold=float(mobile_cfg["threshold"]),
    )
    assert engine.modalities == list(_MODALITIES), engine.modalities
    assert engine.fused_dim == 512, engine.fused_dim
    print(f"engine.modalities = {engine.modalities}  weights = {engine.weights}")
    print(f"threshold_4 (val) = {engine.threshold}")
    print(f"threshold_3 (val) = {mobile_cfg.get('threshold_3')}")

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
    states = engine._states  # noqa: SLF001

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
    print(f"test users usable (>= {_ENROL_SIZE + 1} all-modality sessions): {len(users)}")

    # Two templates per user: 4-modal under "u", touch-zeroed 3-modal under "u::3".
    for u in users:
        for k in range(_ENROL_SIZE):
            engine.enroll(u, usable[u][k])
            engine.enroll(f"{u}::3", usable[u][k], zero_modalities=_ZERO)

    g4: list[float] = []
    i4: list[float] = []
    g3: list[float] = []
    i3: list[float] = []
    for u in users:
        for k in range(_ENROL_SIZE, len(usable[u])):
            probe = usable[u][k]
            g4.append(float(engine.authenticate(u, probe)["score"]))
            g3.append(float(engine.authenticate(f"{u}::3", probe, zero_modalities=_ZERO)["score"]))
        for v in users:
            if v == u:
                continue
            for probe in usable[v]:
                i4.append(float(engine.authenticate(u, probe)["score"]))
                i3.append(float(engine.authenticate(f"{u}::3", probe, zero_modalities=_ZERO)["score"]))

    eer4, thr4 = compute_eer(np.asarray(g4), np.asarray(i4))
    eer3, thr3 = compute_eer(np.asarray(g3), np.asarray(i3))
    print(f"\nn_genuine = {len(g4)}  n_impostor = {len(i4)}")
    print("=" * 60)
    print(f"4-modal      test EER = {eer4 * 100:.4f}%  (ref {_REF_4MODAL:.4f}%, "
          f"delta {eer4 * 100 - _REF_4MODAL:+.4f} pp)  eer-thr={thr4:.6f}")
    print(f"3-modal (tz) test EER = {eer3 * 100:.4f}%  (ref {_REF_3MODAL:.4f}%, "
          f"delta {eer3 * 100 - _REF_3MODAL:+.4f} pp)  eer-thr={thr3:.6f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
