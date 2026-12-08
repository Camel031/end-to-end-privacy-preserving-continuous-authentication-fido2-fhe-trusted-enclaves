"""Nested cross-validation for the HMOG four-modal EER.

Removes the fusion-weight-selection optimism of the val-selected point estimate
and tightens the bootstrap CI by pooling the held-out subjects.

Design (feasible with the FIXED encoders trained on the 69 train subjects):
  - Eval pool = val + test subjects (30). The 69 train subjects are EXCLUDED
    because their data trained the encoders (their embeddings are contaminated).
    Caveat: val was used for checkpoint selection by val LOSS (weak optimism);
    the dominant optimism (fusion-weight selection by val EER) is what the nested
    CV removes.
  - Outer K-fold (5) over the 30 pool subjects. For each fold, the fusion weights
    are chosen on the inner 24 subjects (min inner fusion EER over the same weight
    grid as the main eval) and applied to the 6 out-of-fold subjects. Genuine and
    impostor distances for the out-of-fold subjects use the fold's weights and an
    impostor gallery drawn from the same fold (internally consistent).
  - Pooled out-of-fold EER = EER over all folds' out-of-fold genuine/impostor
    scores. Subject-level bootstrap over the 30 subjects gives the CI.
  - Also reports the selection-free equal-weight four-modal EER on the same 30-
    subject pool with a full-gallery full-subject bootstrap (the clean tighter-CI
    reference).

Output: docs/eval/hmog_nested_cv.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.hmog_loader import load_hmog
from src.data.dataset_split import load_split_index
from src.data.feature_engineer import fit_scaler, transform_sessions
from src.data.window_sampler import make_windows, window_sessions
from src.model.transformer_encoder import TransformerBiEncoder

_MODS = ("keystroke", "touch", "accel", "gyro")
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


def _fuse_subject(embs, u, w):
    n = len(embs["keystroke"][u])
    return [_concat_norm([embs[m][u][k] for m in _MODS], w) for k in range(n)]


def _fusion_eer(embs, subjects, w):
    fused = {u: _fuse_subject(embs, u, w) for u in subjects}
    g, i = [], []
    for u in subjects:
        tl = fused[u]
        if len(tl) < _ENROL + 1:
            continue
        tpl = np.mean(np.stack(tl[:_ENROL]), axis=0)
        tpl /= max(np.linalg.norm(tpl), 1e-12)
        for k in range(_ENROL, len(tl)):
            g.append(float(np.linalg.norm(tpl - tl[k])))
        for v in subjects:
            if v == u:
                continue
            for vv in fused[v]:
                i.append(float(np.linalg.norm(tpl - vv)))
    return _fast_eer(np.asarray(g), np.asarray(i)) * 100.0


def _solo_eer(embs, subjects):
    out = {}
    for m in _MODS:
        g, i = [], []
        for u in subjects:
            tl = embs[m][u]
            if len(tl) < _ENROL + 1:
                continue
            tpl = np.mean(np.stack(tl[:_ENROL]), axis=0)
            tpl /= max(np.linalg.norm(tpl), 1e-12)
            for k in range(_ENROL, len(tl)):
                pv = tl[k] / max(np.linalg.norm(tl[k]), 1e-12)
                g.append(float(np.linalg.norm(tpl - pv)))
            for v in subjects:
                if v == u:
                    continue
                for vv in embs[m][v]:
                    pv = vv / max(np.linalg.norm(vv), 1e-12)
                    i.append(float(np.linalg.norm(tpl - pv)))
        out[m] = _fast_eer(np.asarray(g), np.asarray(i)) * 100.0
    return out


def _weight_grid(solo):
    grid = [("equal_0.25", (0.25, 0.25, 0.25, 0.25))]
    for idx, m in enumerate(_MODS):
        w = [0.0, 0.0, 0.0, 0.0]
        w[idx] = 1.0
        grid.append((f"solo_{m}", tuple(w)))
    for idx, m in enumerate(_MODS):
        w = [1.0 / 3.0] * 4
        w[idx] = 0.0
        grid.append((f"drop_{m}", tuple(w)))
    ranked = sorted(_MODS, key=lambda m: solo[m])
    top2 = ranked[:2]
    ti = [_MODS.index(m) for m in top2]
    for split in (0.5, 0.6, 0.7):
        w = [0.0, 0.0, 0.0, 0.0]
        w[ti[0]] = split
        w[ti[1]] = 1.0 - split
        grid.append((f"top2_{top2[0]}{split:.2f}", tuple(w)))
    top3 = ranked[:3]
    w = [0.0, 0.0, 0.0, 0.0]
    w[_MODS.index(top3[0])] = 0.4
    w[_MODS.index(top3[1])] = 0.3
    w[_MODS.index(top3[2])] = 0.3
    grid.append(("top3_0.4_0.3_0.3", tuple(w)))
    inv = np.asarray([1.0 / max(solo[m], 1e-3) for m in _MODS])
    inv = inv / inv.sum()
    grid.append(("inverse_eer", tuple(float(x) for x in inv)))
    seen, dedup = set(), []
    for lab, w in grid:
        key = tuple(round(x, 4) for x in w)
        if key not in seen:
            seen.add(key)
            dedup.append((lab, w))
    return dedup


def _subject_bootstrap(per_subj_g, per_subj_i, subjects, B, seed):
    rng = np.random.default_rng(seed)
    n = len(subjects)
    out = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        sample = [subjects[j] for j in idx]
        g = np.concatenate([per_subj_g[u] for u in sample]) if sample else np.array([])
        i = np.concatenate([per_subj_i[u] for u in sample]) if sample else np.array([])
        out[b] = _fast_eer(g, i) * 100.0
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--fold-seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("docs/eval/hmog_nested_cv.json"))
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfgs = {m: yaml.safe_load(Path(f"configs/hmog_{m}.yaml").read_text()) for m in _MODS}
    kd = cfgs["keystroke"]["data"]
    ks, to, ac, gy = load_hmog(
        Path(kd["bbmas_root_dir"]),
        n_sessions_per_user=kd.get("bbmas_n_sessions", 24),
        min_events_per_session=kd.get("bbmas_min_events", 16),
        task_filter=kd.get("hmog_task_filter", "writing"),
        touch_source=kd.get("hmog_touch_source", "TouchEvent"),
        imu_decimate=kd.get("hmog_imu_decimate", 4),
        min_imu_events=kd.get("hmog_min_imu_events", 200))
    sess = {"keystroke": ks, "touch": to, "accel": ac, "gyro": gy}
    split_idx = load_split_index(Path(cfgs["keystroke"]["training"]["splits_path"]))
    train_users = split_idx["train"]
    pool = [u for u in (split_idx["val"] + split_idx["test"])
            if all(u in sess[m] for m in _MODS)]
    pool = sorted(pool)
    print(f"Eval pool (val+test held-out subjects): {len(pool)}")

    scalers, passth, models = {}, {}, {}
    for m in _MODS:
        scalers[m], passth[m] = _scaler_and_passthrough(cfgs[m], sess[m], train_users)
        models[m] = _load_model(cfgs[m], Path(f"models/hmog_{m}_s0/best_model.pt"), device)

    # Embed every pool subject's sessions under every modality.
    embs = {m: {} for m in _MODS}
    for u in pool:
        keep = {m: [] for m in _MODS}
        n_sess = min(len(sess[m][u]) for m in _MODS)
        for k in range(n_sess):
            per, good = {}, True
            for m in _MODS:
                e = _embed_session(sess[m][u][k], cfgs[m]["data"]["sequence_length"],
                                   cfgs[m]["data"]["bbmas_window_stride"],
                                   scalers[m], passth[m], models[m], device)
                if e is None:
                    good = False
                    break
                per[m] = e
            if good:
                for m in _MODS:
                    keep[m].append(per[m])
        if all(len(keep[m]) >= _ENROL + 1 for m in _MODS):
            for m in _MODS:
                embs[m][u] = keep[m]
    pool = [u for u in pool if u in embs["keystroke"]]
    print(f"Subjects with all-modality embeddings: {len(pool)}")

    # ---- Nested CV: fold-internal weight selection, out-of-fold scoring ----
    rng = np.random.default_rng(args.fold_seed)
    order = rng.permutation(len(pool))
    K = args.folds
    folds = [[pool[order[j]] for j in range(len(pool)) if j % K == f] for f in range(K)]

    oof_g, oof_i = {}, {}  # per-subject out-of-fold genuine / impostor distances
    fold_report = []
    for f in range(K):
        outer = folds[f]
        inner = [u for u in pool if u not in outer]
        solo = _solo_eer(embs, inner)
        grid = _weight_grid(solo)
        scored = [(lab, w, _fusion_eer(embs, inner, w)) for lab, w in grid]
        best_lab, best_w, best_inner = min(scored, key=lambda t: t[2])
        # out-of-fold: fuse outer subjects with best_w, impostor gallery = outer fold
        fused = {u: _fuse_subject(embs, u, best_w) for u in outer}
        for u in outer:
            tl = fused[u]
            tpl = np.mean(np.stack(tl[:_ENROL]), axis=0)
            tpl /= max(np.linalg.norm(tpl), 1e-12)
            oof_g[u] = np.array([float(np.linalg.norm(tpl - tl[k]))
                                 for k in range(_ENROL, len(tl))])
            imp = []
            for v in outer:
                if v == u:
                    continue
                for vv in fused[v]:
                    imp.append(float(np.linalg.norm(tpl - vv)))
            oof_i[u] = np.array(imp)
        fold_report.append({"fold": f, "n_outer": len(outer), "n_inner": len(inner),
                            "selected_weights_label": best_lab,
                            "selected_weights": [float(x) for x in best_w],
                            "inner_eer": best_inner})
        print(f"  fold {f}: inner={len(inner)} outer={len(outer)} "
              f"selected={best_lab} w={tuple(round(x,3) for x in best_w)} inner_eer={best_inner:.2f}%")

    g_all = np.concatenate([oof_g[u] for u in pool])
    i_all = np.concatenate([oof_i[u] for u in pool])
    nested_point = _fast_eer(g_all, i_all) * 100.0
    print(f"\nNested-CV pooled out-of-fold EER: {nested_point:.3f}%")
    nested_ci = []
    for sd in args.seeds:
        boot = _subject_bootstrap(oof_g, oof_i, pool, args.bootstrap, sd)
        nested_ci.append((float(np.mean(boot)), float(np.percentile(boot, 2.5)),
                          float(np.percentile(boot, 97.5))))
        print(f"  seed {sd}: mean={nested_ci[-1][0]:.3f}% CI95=[{nested_ci[-1][1]:.3f},{nested_ci[-1][2]:.3f}]")

    # ---- Selection-free reference: equal-weight four-modal on the 30 pool, full gallery ----
    W_EQ = (0.25, 0.25, 0.25, 0.25)
    fused_all = {u: _fuse_subject(embs, u, W_EQ) for u in pool}
    eq_g, eq_i = {}, {}
    for u in pool:
        tl = fused_all[u]
        tpl = np.mean(np.stack(tl[:_ENROL]), axis=0)
        tpl /= max(np.linalg.norm(tpl), 1e-12)
        eq_g[u] = np.array([float(np.linalg.norm(tpl - tl[k])) for k in range(_ENROL, len(tl))])
        imp = []
        for v in pool:
            if v == u:
                continue
            for vv in fused_all[v]:
                imp.append(float(np.linalg.norm(tpl - vv)))
        eq_i[u] = np.array(imp)
    eq_point = _fast_eer(np.concatenate([eq_g[u] for u in pool]),
                         np.concatenate([eq_i[u] for u in pool])) * 100.0
    print(f"\nEqual-weight 4-modal (selection-free) pooled EER on {len(pool)} subjects: {eq_point:.3f}%")
    eq_ci = []
    for sd in args.seeds:
        boot = _subject_bootstrap(eq_g, eq_i, pool, args.bootstrap, sd)
        eq_ci.append((float(np.mean(boot)), float(np.percentile(boot, 2.5)),
                      float(np.percentile(boot, 97.5))))
        print(f"  seed {sd}: mean={eq_ci[-1][0]:.3f}% CI95=[{eq_ci[-1][1]:.3f},{eq_ci[-1][2]:.3f}]")

    def _avg_ci(rows):
        a = np.array(rows)
        return {"mean_eer": float(a[:, 0].mean()),
                "ci_low": float(a[:, 1].mean()), "ci_high": float(a[:, 2].mean())}

    report = {
        "dataset": "HMOG smartphone writing sessions (real cross-session)",
        "eval_pool": "val+test held-out subjects (train subjects excluded: encoders trained on them)",
        "n_pool_subjects": len(pool),
        "folds": args.folds, "fold_seed": args.fold_seed,
        "bootstrap_B": args.bootstrap, "seeds": args.seeds,
        "nested_cv": {"point_eer": nested_point, "bootstrap_ci": _avg_ci(nested_ci),
                      "per_fold": fold_report},
        "equal_weight_reference": {"point_eer": eq_point, "bootstrap_ci": _avg_ci(eq_ci)},
    }
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
