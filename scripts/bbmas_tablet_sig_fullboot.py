"""Full subject-level bootstrap for the gyro-value contrast (settles 5.1b).

The main significance script (bbmas_tablet_significance.py) resamples only the
template-holder subjects and scores each template against a FIXED impostor
gallery. Adversarial review argued that omitting impostor-gallery-composition
variance understates the CI and that a proper bootstrap -- one that restricts BOTH
the genuine templates AND the impostor gallery to the resampled subject multiset --
would likely push the test delta CI lower bound below 0. That estimate was never
measured. This script measures it.

For each config it precomputes, per user u: the enrolment template, the genuine
distances (template vs u's own later probes), and Dcross[u][v] = template_u vs
every fused session of user v. A bootstrap draw resamples the subject list with
replacement; genuine and impostor pools are then rebuilt ENTIRELY from the
resampled multiset (impostor pairs = ordered (a,b) in sample x sample with
different users), so gallery composition varies draw to draw. Paired: the same
resampled multiset drives both configs.

Compares drop_gyro (no gyro) vs equal 4-modal (add gyro) on val and test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.bbmas_tablet_loader import load_bbmas_tablet
from src.data.hmog_loader import load_hmog
from src.data.dataset_split import load_split_index
from src.data.feature_engineer import fit_scaler, transform_sessions
from src.data.window_sampler import make_windows, window_sessions
from src.model.transformer_encoder import TransformerBiEncoder

_MODALITIES = ("keystroke", "touch", "accel", "gyro")
_THIRD = 1.0 / 3.0
_CONFIGS = {
    "solo_keystroke": (1.0, 0.0, 0.0, 0.0),
    "drop_gyro_no_gyro": (_THIRD, _THIRD, _THIRD, 0.0),
    "drop_touch_no_touch": (_THIRD, 0.0, _THIRD, _THIRD),
    "equal_4modal": (0.25, 0.25, 0.25, 0.25),
}
# Primary contrast: does multimodal fusion beat the strongest solo modality?
_DELTA = ("solo_keystroke", "equal_4modal")
_ENROL = 3


def _load_model(cfg, ckpt, device):
    m = TransformerBiEncoder(
        num_features=cfg["data"]["num_features"], d_model=cfg["model"]["d_model"],
        n_heads=cfg["model"]["n_heads"], n_layers=cfg["model"]["n_layers"],
        d_ff=cfg["model"]["d_ff"], dropout=cfg["model"]["dropout"],
        embedding_dim=cfg["model"]["embedding_dim"],
        key_vocab_size=cfg["model"].get("key_vocab_size", 0)).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)["model_state_dict"])
    m.eval()
    return m


def _embed_session(arr, seq_len, stride, scaler, passthrough, model, device):
    wins = make_windows(arr, seq_len, stride, True)
    if not wins:
        return None
    scaled = transform_sessions({"_": wins}, scaler, passthrough_columns=passthrough)["_"]
    x = torch.from_numpy(np.stack(scaled, axis=0)).to(device)
    with torch.no_grad():
        e = model(x).cpu().numpy().mean(axis=0)
    return e / max(np.linalg.norm(e), 1e-12)


def _scaler_and_passthrough(cfg, all_sessions, train_users):
    passthrough = ((cfg["data"]["num_features"] - 1,)
                   if cfg["data"].get("use_key_embedding", False) else ())
    train_w = window_sessions(
        {u: all_sessions[u] for u in train_users if u in all_sessions},
        window_size=cfg["data"]["sequence_length"],
        stride=cfg["data"]["bbmas_window_stride"], pad_remainder=True)
    return fit_scaler(train_w, passthrough_columns=passthrough,
                      clip_percentile=cfg["data"].get("scaler_clip_percentile")), passthrough


def _concat_norm(vecs, w):
    v = np.concatenate([wi * x for wi, x in zip(w, vecs)])
    return v / max(np.linalg.norm(v), 1e-12)


def _fast_eer(g, i, n_thr=4000):
    if len(g) == 0 or len(i) == 0:
        return float("nan")
    gs, is_ = np.sort(g), np.sort(i)
    lo, hi = min(gs[0], is_[0]), max(gs[-1], is_[-1])
    t = np.linspace(lo, hi, n_thr)
    far = np.searchsorted(is_, t, side="right") / len(is_)
    frr = 1.0 - np.searchsorted(gs, t, side="right") / len(gs)
    k = int(np.argmin(np.abs(far - frr)))
    return float((far[k] + frr[k]) / 2.0)


def _build_per_user(embs, weights):
    """Per user: template, own genuine dists, fused session list."""
    users = list(embs["keystroke"].keys())
    fused = {u: [_concat_norm([embs[m][u][k] for m in _MODALITIES], weights)
                 for k in range(len(embs["keystroke"][u]))] for u in users}
    tpl, g_own = {}, {}
    for u in users:
        t = np.mean(np.stack(fused[u][:_ENROL]), axis=0)
        t = t / max(np.linalg.norm(t), 1e-12)
        tpl[u] = t
        g_own[u] = np.array([float(np.linalg.norm(t - fused[u][k]))
                             for k in range(_ENROL, len(fused[u]))])
    # Dcross[a][b] = template_a vs each fused session of b (a != b).
    dcross = {a: {} for a in users}
    for a in users:
        for b in users:
            if a == b:
                continue
            dcross[a][b] = np.array([float(np.linalg.norm(tpl[a] - s)) for s in fused[b]])
    return users, g_own, dcross


def _full_bootstrap(users, per_cfg, B, seed):
    """Resample subjects; rebuild genuine + impostor from the resampled multiset."""
    rng = np.random.default_rng(seed)
    n = len(users)
    labels = list(per_cfg.keys())
    boot = {lab: np.empty(B) for lab in labels}
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        sample = [users[j] for j in idx]
        for lab in labels:
            g_own, dcross = per_cfg[lab]
            g = np.concatenate([g_own[u] for u in sample])
            imp = []
            for a in sample:
                for bb in sample:
                    if a != bb:
                        imp.append(dcross[a][bb])
            i = np.concatenate(imp) if imp else np.array([])
            boot[lab][b] = _fast_eer(g, i) * 100.0
    return boot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="bbmas_tablet", choices=["bbmas_tablet", "hmog"])
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    prefix = args.dataset
    if args.out is None:
        args.out = Path(f"docs/eval/{prefix}_sig_fullboot.json")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfgs = {m: yaml.safe_load(Path(f"configs/{prefix}_{m}.yaml").read_text()) for m in _MODALITIES}
    kd = cfgs["keystroke"]["data"]
    root = Path(kd["bbmas_root_dir"])
    if args.dataset == "hmog":
        ks, to, ac, gy = load_hmog(
            root, n_sessions_per_user=kd.get("bbmas_n_sessions", 24),
            min_events_per_session=kd.get("bbmas_min_events", 16),
            task_filter=kd.get("hmog_task_filter", "writing"),
            touch_source=kd.get("hmog_touch_source", "TouchEvent"),
            imu_decimate=kd.get("hmog_imu_decimate", 4),
            min_imu_events=kd.get("hmog_min_imu_events", 200))
    else:
        ks, to, ac, gy = load_bbmas_tablet(
            root, n_sessions_per_user=kd.get("bbmas_n_sessions", 10),
            min_events_per_session=kd.get("bbmas_min_events", 16))
    sess = {"keystroke": ks, "touch": to, "accel": ac, "gyro": gy}
    split_idx = load_split_index(Path(cfgs["keystroke"]["training"]["splits_path"]))
    train_users = split_idx["train"]
    scalers, passth, models = {}, {}, {}
    for m in _MODALITIES:
        scalers[m], passth[m] = _scaler_and_passthrough(cfgs[m], sess[m], train_users)
        models[m] = _load_model(cfgs[m], Path(f"models/{prefix}_{m}_s0/best_model.pt"), device)

    report = {"bootstrap_B": args.bootstrap, "seeds": args.seeds,
              "note": "full subject bootstrap: genuine AND impostor rebuilt from resampled multiset", "splits": {}}
    for split in ("val", "test"):
        users0 = [u for u in split_idx[split] if all(u in sess[m] for m in _MODALITIES)]
        embs = {m: {} for m in _MODALITIES}
        for u in users0:
            keep = {m: [] for m in _MODALITIES}
            n_sess = min(len(sess[m][u]) for m in _MODALITIES)
            ok_all = True
            for k in range(n_sess):
                per = {}
                good = True
                for m in _MODALITIES:
                    e = _embed_session(sess[m][u][k], cfgs[m]["data"]["sequence_length"],
                                       cfgs[m]["data"]["bbmas_window_stride"],
                                       scalers[m], passth[m], models[m], device)
                    if e is None:
                        good = False
                        break
                    per[m] = e
                if good:
                    for m in _MODALITIES:
                        keep[m].append(per[m])
            if all(len(keep[m]) >= _ENROL + 1 for m in _MODALITIES):
                for m in _MODALITIES:
                    embs[m][u] = keep[m]
        per_cfg = {}
        point = {}
        for lab, w in _CONFIGS.items():
            users, g_own, dcross = _build_per_user(embs, w)
            per_cfg[lab] = (g_own, dcross)
            g_all = np.concatenate([g_own[u] for u in users])
            imp = [dcross[a][b] for a in users for b in users if a != b]
            i_all = np.concatenate(imp)
            point[lab] = _fast_eer(g_all, i_all) * 100.0
        n_users = len(users)
        print(f"=== {split} users={n_users} ===")
        for lab in _CONFIGS:
            print(f"  {lab:<20} point EER={point[lab]:.3f}%")
        seed_rows = []
        percfg_ci = {lab: [] for lab in _CONFIGS}
        for sd in args.seeds:
            boot = _full_bootstrap(users, per_cfg, args.bootstrap, sd)
            for lab in _CONFIGS:
                percfg_ci[lab].append((float(np.mean(boot[lab])),
                                       float(np.percentile(boot[lab], 2.5)),
                                       float(np.percentile(boot[lab], 97.5))))
            a, b = _DELTA
            delta = boot[a] - boot[b]
            row = {"seed": int(sd),
                   "contrast": f"{a}_minus_{b}",
                   "delta_mean_pp": float(np.mean(delta)),
                   "ci_low": float(np.percentile(delta, 2.5)),
                   "ci_high": float(np.percentile(delta, 97.5)),
                   "p_fusion_better": float(np.mean(delta > 0.0))}
            seed_rows.append(row)
            print(f"  seed {sd}: {b} EER CI95="
                  f"[{np.percentile(boot[b],2.5):.2f},{np.percentile(boot[b],97.5):.2f}]  "
                  f"delta({a}-{b}) mean={row['delta_mean_pp']:+.3f}pp "
                  f"CI95=[{row['ci_low']:+.3f},{row['ci_high']:+.3f}] "
                  f"P({b}<{a})={row['p_fusion_better']:.3f}")
        percfg_summary = {}
        for lab in _CONFIGS:
            arr = np.array(percfg_ci[lab])
            percfg_summary[lab] = {"mean_eer": float(arr[:, 0].mean()),
                                   "ci_low": float(arr[:, 1].mean()),
                                   "ci_high": float(arr[:, 2].mean())}
        report["splits"][split] = {"n_users": n_users, "point_eer": point,
                                    "per_config_bootstrap_ci": percfg_summary,
                                    "delta_seeds": seed_rows}
    args.out.write_text(json.dumps(report, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
