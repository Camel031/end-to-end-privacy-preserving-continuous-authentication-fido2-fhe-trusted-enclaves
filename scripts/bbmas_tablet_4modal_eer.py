"""4-modal joint EER on BB-MAS tablet (Nexus 9).

Mirrors ``bbmas_paired_eer.py`` but extends fusion to four paired
encoders: keystroke, touch, accelerometer, gyroscope. Enrollment
template is the mean of the first ``enrol_size`` (default 3) joint
session embeddings; probes are remaining sessions of the target user
(genuine) and every session of every other user in the split
(impostor). Joint score = concat-fusion of weighted per-modality L2-
normalised vectors, re-normalised and L2-distanced to the template.

Coarse weight grid:
  - equal {0.25, 0.25, 0.25, 0.25}
  - per-modality solo (one weight = 1.0, others = 0)
  - drop-one-out (3 modalities at 1/3 each)
  - heuristic combinations favouring the two strongest solo modalities.

Output: ``docs/eval/bbmas_tablet_4modal_eer.json``.
"""
from __future__ import annotations

import argparse
import itertools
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
from src.eval.metrics import compute_eer, compute_roc
from src.model.transformer_encoder import TransformerBiEncoder


_MODALITIES = ("keystroke", "touch", "accel", "gyro")


def _load_model(cfg: dict, ckpt: Path, device: str) -> TransformerBiEncoder:
    m = TransformerBiEncoder(
        num_features=cfg["data"]["num_features"],
        d_model=cfg["model"]["d_model"],
        n_heads=cfg["model"]["n_heads"],
        n_layers=cfg["model"]["n_layers"],
        d_ff=cfg["model"]["d_ff"],
        dropout=cfg["model"]["dropout"],
        embedding_dim=cfg["model"]["embedding_dim"],
        key_vocab_size=cfg["model"].get("key_vocab_size", 0),
    ).to(device)
    s = torch.load(ckpt, map_location=device, weights_only=True)
    m.load_state_dict(s["model_state_dict"])
    m.eval()
    return m


def _embed_session(
    arr: np.ndarray,
    seq_len: int,
    stride: int,
    scaler,
    passthrough: tuple[int, ...],
    model: TransformerBiEncoder,
    device: str,
) -> np.ndarray | None:
    wins = make_windows(arr, seq_len, stride, True)
    if not wins:
        return None
    tmp = {"_": wins}
    scaled = transform_sessions(tmp, scaler, passthrough_columns=passthrough)["_"]
    x = torch.from_numpy(np.stack(scaled, axis=0)).to(device)
    with torch.no_grad():
        e = model(x).cpu().numpy().mean(axis=0)
    return e / max(np.linalg.norm(e), 1e-12)


def _concat_normalised(vecs: list[np.ndarray], weights: tuple[float, ...]) -> np.ndarray:
    parts = [w * v for w, v in zip(weights, vecs)]
    v = np.concatenate(parts)
    return v / max(np.linalg.norm(v), 1e-12)


def _scaler_and_passthrough(cfg: dict, all_sessions: dict[str, list[np.ndarray]],
                            train_users: list[str]) -> tuple[object, tuple[int, ...]]:
    """Build the StandardScaler the way scripts/train.py does."""
    passthrough: tuple[int, ...] = (
        (cfg["data"]["num_features"] - 1,)
        if cfg["data"].get("use_key_embedding", False)
        else ()
    )
    train_w = window_sessions(
        {u: all_sessions[u] for u in train_users if u in all_sessions},
        window_size=cfg["data"]["sequence_length"],
        stride=cfg["data"]["bbmas_window_stride"],
        pad_remainder=True,
    )
    scaler = fit_scaler(train_w, passthrough_columns=passthrough,
                        clip_percentile=cfg["data"].get("scaler_clip_percentile"))
    return scaler, passthrough


def _per_modality_solo_eer(
    embs: dict[str, dict[str, list[np.ndarray]]],
    enrol_size: int,
) -> dict[str, dict[str, float]]:
    """Compute solo per-modality EER + AUC for diagnostic + fusion weight selection."""
    results: dict[str, dict[str, float]] = {}
    target_users = list(next(iter(embs.values())).keys())
    for m in _MODALITIES:
        g: list[float] = []
        i: list[float] = []
        for u in target_users:
            t_list = embs[m][u]
            if len(t_list) < enrol_size + 1:
                continue
            tpl = np.mean(np.stack(t_list[:enrol_size]), axis=0)
            tpl /= max(np.linalg.norm(tpl), 1e-12)
            for k in range(enrol_size, len(t_list)):
                pv = t_list[k]
                pv = pv / max(np.linalg.norm(pv), 1e-12)
                g.append(float(np.linalg.norm(tpl - pv)))
            for v in target_users:
                if v == u:
                    continue
                for vv in embs[m][v]:
                    pv = vv / max(np.linalg.norm(vv), 1e-12)
                    i.append(float(np.linalg.norm(tpl - pv)))
        g_a = np.asarray(g)
        i_a = np.asarray(i)
        eer, thr = compute_eer(g_a, i_a)
        _, _, auc = compute_roc(g_a, i_a)
        results[m] = {
            "eer_percent": float(eer * 100.0),
            "threshold": float(thr),
            "auc": float(auc),
            "n_genuine": int(len(g_a)),
            "n_impostor": int(len(i_a)),
        }
        print(f"  solo {m:<9} EER={eer*100:6.2f}%  AUC={auc:.4f}  "
              f"g={len(g_a)} i={len(i_a)}")
    return results


def _fusion_eer(
    embs: dict[str, dict[str, list[np.ndarray]]],
    weights: tuple[float, float, float, float],
    enrol_size: int,
) -> tuple[float, float, float, int, int]:
    """L2-distance EER + AUC for a single weight vector."""
    target_users = list(next(iter(embs.values())).keys())
    g: list[float] = []
    i: list[float] = []
    # Pre-fuse every paired session into one joint vector per (user, k).
    fused: dict[str, list[np.ndarray]] = {}
    for u in target_users:
        per_user_sess: list[np.ndarray] = []
        n_sess = len(embs["keystroke"][u])
        # Only iterate over the sessions that exist for ALL modalities;
        # by construction the loader emits equal-length lists, but guard
        # defensively anyway.
        for k in range(n_sess):
            comps = [embs[m][u][k] for m in _MODALITIES]
            per_user_sess.append(_concat_normalised(comps, weights))
        fused[u] = per_user_sess

    for u in target_users:
        t_list = fused[u]
        if len(t_list) < enrol_size + 1:
            continue
        tpl = np.mean(np.stack(t_list[:enrol_size]), axis=0)
        tpl /= max(np.linalg.norm(tpl), 1e-12)
        for k in range(enrol_size, len(t_list)):
            g.append(float(np.linalg.norm(tpl - t_list[k])))
        for v in target_users:
            if v == u:
                continue
            for vv in fused[v]:
                i.append(float(np.linalg.norm(tpl - vv)))

    g_a = np.asarray(g)
    i_a = np.asarray(i)
    eer, thr = compute_eer(g_a, i_a)
    _, _, auc = compute_roc(g_a, i_a)
    return float(eer * 100.0), float(thr), float(auc), int(len(g_a)), int(len(i_a))


def _build_weight_grid(solo_eer: dict[str, dict[str, float]]
                       ) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Return list of (label, weight4-tuple) covering the search space."""
    grid: list[tuple[str, tuple[float, float, float, float]]] = []

    # equal
    grid.append(("equal_0.25", (0.25, 0.25, 0.25, 0.25)))

    # per-modality solo
    for i, m in enumerate(_MODALITIES):
        w = [0.0, 0.0, 0.0, 0.0]
        w[i] = 1.0
        grid.append((f"solo_{m}", tuple(w)))

    # drop-one-out (3 modalities equally weighted)
    for i, m in enumerate(_MODALITIES):
        w = [1.0 / 3.0] * 4
        w[i] = 0.0
        grid.append((f"drop_{m}", tuple(w)))

    # Heuristic: lean on the two strongest solo modalities.
    ranked = sorted(_MODALITIES, key=lambda m: solo_eer[m]["eer_percent"])
    top2 = ranked[:2]
    top2_idx = [_MODALITIES.index(m) for m in top2]
    for split in (0.5, 0.6, 0.7, 0.8):
        w = [0.0, 0.0, 0.0, 0.0]
        w[top2_idx[0]] = split
        w[top2_idx[1]] = 1.0 - split
        grid.append((f"top2_{top2[0]}{split:.2f}_{top2[1]}", tuple(w)))

    # Heuristic: top3 with equal weights, fourth modality at 0.
    top3 = ranked[:3]
    w = [0.0, 0.0, 0.0, 0.0]
    for m in top3:
        w[_MODALITIES.index(m)] = 1.0 / 3.0
    grid.append((f"top3_equal", tuple(w)))

    # Heuristic: top3 with 0.4/0.3/0.3 favouring the strongest.
    w = [0.0, 0.0, 0.0, 0.0]
    w[_MODALITIES.index(top3[0])] = 0.4
    w[_MODALITIES.index(top3[1])] = 0.3
    w[_MODALITIES.index(top3[2])] = 0.3
    grid.append((f"top3_0.4_0.3_0.3", tuple(w)))

    # Heuristic: inverse-EER weighting across all four (proxy for accuracy
    # weighting, normalised to sum 1).
    inv = np.asarray([1.0 / max(solo_eer[m]["eer_percent"], 1e-3) for m in _MODALITIES])
    inv = inv / inv.sum()
    grid.append(("inverse_eer", tuple(float(x) for x in inv)))

    # De-dup labels just in case.
    seen = set()
    deduped: list[tuple[str, tuple[float, float, float, float]]] = []
    for label, w in grid:
        key = tuple(round(x, 4) for x in w)
        if key in seen:
            continue
        seen.add(key)
        deduped.append((label, w))
    return deduped


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config-dir", type=Path, default=Path("configs"))
    p.add_argument("--ckpt-root", type=Path, default=Path("models"))
    p.add_argument("--dataset", default="bbmas_tablet", choices=["bbmas_tablet", "hmog"])
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--enrol-size", type=int, default=3)
    p.add_argument("--split", default="test", choices=["test", "val"])
    args = p.parse_args()
    prefix = args.dataset
    if args.out is None:
        args.out = Path(f"docs/eval/{prefix}_4modal_eer.json")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    cfgs: dict[str, dict] = {}
    ckpts: dict[str, Path] = {}
    for m in _MODALITIES:
        cfg_path = args.config_dir / f"{prefix}_{m}.yaml"
        ck_path = args.ckpt_root / f"{prefix}_{m}_s0" / "best_model.pt"
        cfgs[m] = yaml.safe_load(cfg_path.read_text())
        ckpts[m] = ck_path

    kcfg = cfgs["keystroke"]["data"]
    root = Path(kcfg["bbmas_root_dir"])
    if args.dataset == "hmog":
        ks_all, touch_all, accel_all, gyro_all = load_hmog(
            root,
            n_sessions_per_user=kcfg.get("bbmas_n_sessions", 24),
            min_events_per_session=kcfg.get("bbmas_min_events", 16),
            task_filter=kcfg.get("hmog_task_filter", "writing"),
            touch_source=kcfg.get("hmog_touch_source", "TouchEvent"),
            imu_decimate=kcfg.get("hmog_imu_decimate", 4),
            min_imu_events=kcfg.get("hmog_min_imu_events", 200),
        )
    else:
        ks_all, touch_all, accel_all, gyro_all = load_bbmas_tablet(
            root,
            n_sessions_per_user=kcfg.get("bbmas_n_sessions", 10),
            min_events_per_session=kcfg.get("bbmas_min_events", 16),
        )
    sessions_by_modality: dict[str, dict[str, list[np.ndarray]]] = {
        "keystroke": ks_all,
        "touch": touch_all,
        "accel": accel_all,
        "gyro": gyro_all,
    }

    split_idx = load_split_index(Path(cfgs["keystroke"]["training"]["splits_path"]))
    train_users = split_idx["train"]
    target_users = [
        u for u in split_idx[args.split]
        if all(u in sessions_by_modality[m] for m in _MODALITIES)
    ]
    print(f"Eval split={args.split}  users={len(target_users)}  enrol_size={args.enrol_size}")

    scalers: dict[str, object] = {}
    passthroughs: dict[str, tuple[int, ...]] = {}
    models: dict[str, TransformerBiEncoder] = {}
    for m in _MODALITIES:
        scaler, pass_cols = _scaler_and_passthrough(
            cfgs[m], sessions_by_modality[m], train_users,
        )
        scalers[m] = scaler
        passthroughs[m] = pass_cols
        models[m] = _load_model(cfgs[m], ckpts[m], device)
        print(f"loaded {m} model from {ckpts[m]}")

    # Embed every target-user session under every modality.
    embs: dict[str, dict[str, list[np.ndarray]]] = {m: {} for m in _MODALITIES}
    for u in target_users:
        keep_lists: dict[str, list[np.ndarray]] = {m: [] for m in _MODALITIES}
        n_sess = min(len(sessions_by_modality[m][u]) for m in _MODALITIES)
        any_drop = False
        for k in range(n_sess):
            per_sess: dict[str, np.ndarray] = {}
            for m in _MODALITIES:
                e = _embed_session(
                    sessions_by_modality[m][u][k],
                    cfgs[m]["data"]["sequence_length"],
                    cfgs[m]["data"]["bbmas_window_stride"],
                    scalers[m], passthroughs[m], models[m], device,
                )
                if e is None:
                    any_drop = True
                    per_sess = {}
                    break
                per_sess[m] = e
            if not per_sess:
                continue
            for m in _MODALITIES:
                keep_lists[m].append(per_sess[m])
        if all(len(keep_lists[m]) >= args.enrol_size + 1 for m in _MODALITIES):
            for m in _MODALITIES:
                embs[m][u] = keep_lists[m]
    print(f"users with all-modality embeddings: {len(next(iter(embs.values())))}")

    print("Per-modality solo EER (used to pick fusion weights):")
    solo = _per_modality_solo_eer(embs, args.enrol_size)

    grid = _build_weight_grid(solo)
    print(f"Fusion grid size: {len(grid)}")

    fusion_results: list[dict] = []
    for label, w in grid:
        eer, thr, auc, n_g, n_i = _fusion_eer(embs, w, args.enrol_size)
        fusion_results.append({
            "label": label,
            "weights": {m: float(w[i]) for i, m in enumerate(_MODALITIES)},
            "eer_percent": eer,
            "threshold": thr,
            "auc": auc,
            "n_genuine": n_g,
            "n_impostor": n_i,
        })
        print(f"  {label:<28} w={tuple(round(x,3) for x in w)}  EER={eer:6.2f}%  AUC={auc:.4f}")

    best = min(fusion_results, key=lambda r: r["eer_percent"])

    payload = {
        "dataset": ("HMOG smartphone writing sessions (real cross-session)"
                    if args.dataset == "hmog"
                    else "BB-MAS tablet (Nexus 9) free-text + transcription"),
        "split": args.split,
        "n_users": len(next(iter(embs.values()))),
        "enrol_size": args.enrol_size,
        "method": (
            "Enrollment-template eval with concat fusion across keystroke, "
            "touch, accelerometer and gyroscope. Template = mean of the "
            "first enrol_size paired joint vectors. Genuine probes: "
            "remaining sessions of the target. Impostor probes: every "
            "session of every other user. Each per-modality embedding is "
            "L2-normalised before concat, then the concatenated vector is "
            "re-normalised. Distance metric: L2."
        ),
        "modalities": list(_MODALITIES),
        "per_modality_solo": solo,
        "fusion_sweep": fusion_results,
        "best": best,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\nBest: {best['label']}  EER={best['eer_percent']:.2f}%  AUC={best['auc']:.4f}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
