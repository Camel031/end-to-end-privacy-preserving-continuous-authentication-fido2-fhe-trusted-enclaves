"""End-to-end 4-modal host-path verification (real checkpoints + BB-MAS data).

Proves the N-modal MobileBiometricEngine enrolls + authenticates over all four
modalities: a genuine same-sample probe must give ~0 fused distance (verdict
True) and a 512-d fused vector. Skips when artifacts or the BB-MAS dataset are
absent. Slow (loads four encoders + data).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

_MODS = ("keystroke", "touch", "accel", "gyro")


def _spec(name, weight):
    from src.server.mobile_engine import ModalitySpec
    run = Path(f"models/bbmas_tablet_{name}_s0")
    return ModalitySpec(name, run / "best_model.pt", run / "scaler.pkl", weight)


def _have() -> bool:
    for m in _MODS:
        run = Path(f"models/bbmas_tablet_{m}_s0")
        if not (run / "best_model.pt").is_file() or not (run / "scaler.pkl").is_file():
            return False
    return Path("data/bbmas/BB-MAS_Dataset").is_dir()


@pytest.fixture(scope="module")
def four_modal_user():
    if not _have():
        pytest.skip("4-modal artifacts or BB-MAS dataset missing")
    from src.data.bbmas_tablet_loader import load_bbmas_tablet
    by_mod = dict(zip(
        _MODS,
        load_bbmas_tablet(Path("data/bbmas/BB-MAS_Dataset"),
                          n_sessions_per_user=10, min_events_per_session=16),
    ))
    # A user present in all four with a long-enough first session per modality.
    common = set.intersection(*(set(by_mod[m]) for m in _MODS))
    min_len = {"keystroke": 64, "touch": 128, "accel": 128, "gyro": 128}
    for uid in sorted(common):
        if all(by_mod[m][uid] and by_mod[m][uid][0].shape[0] >= min_len[m] for m in _MODS):
            return uid, {m: by_mod[m][uid][0] for m in _MODS}
    pytest.skip("no BB-MAS user long enough in all four modalities")


def test_4modal_enroll_authenticate_same_user(four_modal_user):
    from src.server.mobile_engine import MobileBiometricEngine
    uid, feats = four_modal_user
    eng = MobileBiometricEngine(
        [_spec(m, 0.25) for m in _MODS], device="cpu", threshold=0.314671,
    )
    assert eng.modalities == list(_MODS)
    assert eng.fused_dim == 512

    enrol = eng.enroll(uid, feats)
    assert enrol["fused_embedding_dim"] == 512
    assert enrol["n_enrol_samples"] == 1

    res = eng.authenticate(uid, feats)
    assert res["verdict"] is True
    assert res["score"] == pytest.approx(0.0, abs=1e-5)
    assert set(res["distances"]) == set(_MODS)
    assert res["weights"] == {m: 0.25 for m in _MODS}
