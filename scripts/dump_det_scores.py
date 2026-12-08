"""Dump genuine/impostor distance arrays for the paper DET curve.

NON-DESTRUCTIVE. This standalone script reuses the exact scoring and
metric functions of the existing eval scripts; it does not modify them.
It reproduces two operating points reported in the paper:

1. Four-modal best-seed late fusion (keystroke 0.7 + accel 0.3), BB-MAS
   tablet validation split, enrol_size=3, single seed ks0+accel0. The
   paper headline best-seed EER is 8.32%. The scoring is taken verbatim
   from ``scripts.bbmas_tablet_multiseed_eer`` (its ``_fuse_member`` plus
   the genuine/impostor pooling of ``_member_global_eer``), so the dumped
   pools are exactly the ones whose ``compute_eer`` gives 8.32%.

2. Keystroke path (Aalto desktop encoder), test split (3000 users). The
   paper reports 13.21% EER / AUC 0.944. The genuine/impostor pools are
   produced verbatim by ``scripts.multimodal_fusion.per_modality_distances``
   for the "aalto" loader, which is the function whose JSON output the
   paper cites.

For each path the script:
  - rebuilds the genuine (g_a) and impostor (i_a) squared/Euclidean L2
    distance arrays in memory,
  - recomputes EER and AUC with ``src.eval.metrics.compute_eer`` /
    ``compute_roc`` (the project metrics) and prints them,
  - saves the raw arrays to ``docs/eval/det_scores_<path>.npz``.

Run:
    python -m scripts.dump_det_scores --fourmodal
    python -m scripts.dump_det_scores --keystroke
    python -m scripts.dump_det_scores --fourmodal --keystroke
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.bbmas_tablet_loader import load_bbmas_tablet
from src.data.dataset_split import load_split_index
from src.eval.metrics import compute_eer, compute_roc

# Reuse the existing scoring helpers verbatim (no re-implementation).
from scripts.bbmas_tablet_multiseed_eer import (
    _MODALITIES as _MS_MODALITIES,
    _embed_modality_seed,
    _fuse_member,
    _load_model as _ms_load_model,
    _scaler_and_passthrough,
    _template,
)
from scripts.multimodal_fusion import per_modality_distances


def _fourmodal_pools(
    config_dir: Path,
    ckpt_root: Path,
    split: str,
    enrol_size: int,
    ks_weight: float,
    accel_weight: float,
    ks_seed: int,
    accel_seed: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Genuine/impostor L2-distance pools for the single-seed fused path.

    This recreates the pooled genuine/impostor distances of
    ``bbmas_tablet_multiseed_eer._member_global_eer`` for one member
    (ks_seed + accel_seed), which is the exact computation behind the
    paper's 8.32% best-seed number. The fusion (``_fuse_member``) and the
    template/distance math (``_template`` + L2) are imported, not copied.
    """
    weights = (ks_weight, accel_weight)
    cfgs: dict[str, dict] = {}
    for m in _MS_MODALITIES:
        cfg_path = config_dir / f"bbmas_tablet_{m}.yaml"
        cfgs[m] = yaml.safe_load(cfg_path.read_text())

    ks_all, _touch, accel_all, _gyro = load_bbmas_tablet(
        Path(cfgs["keystroke"]["data"]["bbmas_root_dir"]),
        n_sessions_per_user=cfgs["keystroke"]["data"].get("bbmas_n_sessions", 10),
        min_events_per_session=cfgs["keystroke"]["data"].get("bbmas_min_events", 16),
    )
    sessions_by_modality: dict[str, dict[str, list[np.ndarray]]] = {
        "keystroke": ks_all,
        "accel": accel_all,
    }

    split_idx = load_split_index(
        Path(cfgs["keystroke"]["training"]["splits_path"]),
    )
    train_users = split_idx["train"]
    target_users = [
        u for u in split_idx[split]
        if all(u in sessions_by_modality[m] for m in _MS_MODALITIES)
    ]

    scalers: dict[str, object] = {}
    passthroughs: dict[str, tuple[int, ...]] = {}
    embs_by_modality: dict[str, dict[str, list[np.ndarray]]] = {}
    for m, seed in (("keystroke", ks_seed), ("accel", accel_seed)):
        scaler, pass_cols = _scaler_and_passthrough(
            cfgs[m], sessions_by_modality[m], train_users,
        )
        scalers[m] = scaler
        passthroughs[m] = pass_cols
        ckpt = ckpt_root / f"bbmas_tablet_{m}_s{seed}" / "best_model.pt"
        model = _ms_load_model(cfgs[m], ckpt, device)
        embs_by_modality[m] = _embed_modality_seed(
            cfgs[m], sessions_by_modality[m], target_users,
            scaler, pass_cols, model, device,
        )
        del model

    fused = _fuse_member(
        embs_by_modality["keystroke"], embs_by_modality["accel"], weights,
    )

    # Pooled genuine/impostor distances, identical to _member_global_eer.
    users = [u for u in fused if len(fused[u]) >= enrol_size + 1]
    g: list[float] = []
    i: list[float] = []
    for u in users:
        t_list = fused[u]
        tpl = _template(t_list[:enrol_size])
        for k in range(enrol_size, len(t_list)):
            g.append(float(np.linalg.norm(tpl - t_list[k])))
        for v in users:
            if v == u:
                continue
            for vv in fused[v]:
                i.append(float(np.linalg.norm(tpl - vv)))
    return np.asarray(g), np.asarray(i)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config-dir", type=Path, default=Path("configs"))
    p.add_argument("--ckpt-root", type=Path, default=Path("models"))
    p.add_argument("--out-dir", type=Path, default=Path("docs/eval"))
    p.add_argument("--fourmodal", action="store_true")
    p.add_argument("--keystroke", action="store_true")
    p.add_argument("--fourmodal-split", default="val", choices=["test", "val"])
    p.add_argument("--enrol-size", type=int, default=3)
    p.add_argument("--ks-weight", type=float, default=0.7)
    p.add_argument("--accel-weight", type=float, default=0.3)
    p.add_argument(
        "--keystroke-config",
        type=Path,
        default=Path("configs/aalto_supcon_20000u_T0p05_keyemb.yaml"),
    )
    p.add_argument(
        "--keystroke-checkpoint",
        type=Path,
        default=Path("models/aalto_supcon_20000u_T0p05_keyemb_ms_s0/best_model.pt"),
    )
    args = p.parse_args()

    if not (args.fourmodal or args.keystroke):
        args.fourmodal = True
        args.keystroke = True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.fourmodal:
        print("\n=== Four-modal best-seed (ks0+accel0, ks 0.7 / accel 0.3) ===")
        g, i = _fourmodal_pools(
            args.config_dir, args.ckpt_root, args.fourmodal_split,
            args.enrol_size, args.ks_weight, args.accel_weight,
            ks_seed=0, accel_seed=0, device=device,
        )
        eer, thr = compute_eer(g, i)
        _, _, auc = compute_roc(g, i)
        print(f"  n_genuine={g.size}  n_impostor={i.size}")
        print(f"  EER={eer * 100:.4f}%  threshold={thr:.6f}  AUC={auc:.4f}")
        out = args.out_dir / "det_scores_fourmodal.npz"
        np.savez(
            out,
            genuine=g,
            impostor=i,
            eer_percent=eer * 100.0,
            threshold=thr,
            auc=auc,
            split=args.fourmodal_split,
            enrol_size=args.enrol_size,
            ks_weight=args.ks_weight,
            accel_weight=args.accel_weight,
            label="four-modal late fusion (ks 0.7 + accel 0.3), best seed",
        )
        print(f"  wrote {out}")

    if args.keystroke:
        print("\n=== Keystroke path (Aalto desktop encoder, test split) ===")
        ks = per_modality_distances(
            args.keystroke_config, args.keystroke_checkpoint, "aalto", device,
        )
        g = np.asarray(ks["genuine"])
        i = np.asarray(ks["impostor"])
        eer, thr = compute_eer(g, i)
        _, _, auc = compute_roc(g, i)
        print(f"  n_users={ks['n_users']}  n_genuine={g.size}  n_impostor={i.size}")
        print(f"  EER={eer * 100:.4f}%  threshold={thr:.6f}  AUC={auc:.4f}")
        out = args.out_dir / "det_scores_keystroke.npz"
        np.savez(
            out,
            genuine=g,
            impostor=i,
            eer_percent=eer * 100.0,
            threshold=thr,
            auc=auc,
            n_users=ks["n_users"],
            label="keystroke (Aalto desktop encoder), test split",
        )
        print(f"  wrote {out}")


if __name__ == "__main__":
    main()
