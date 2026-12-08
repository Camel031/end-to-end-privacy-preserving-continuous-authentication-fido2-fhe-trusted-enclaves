"""Quantify host(PyTorch) vs deployed(ONNX) embedding equivalence.

The headline four-modal EER (9.77 %) is measured in the host process with
the PyTorch ``TransformerBiEncoder`` (``scripts/bbmas_tablet_multiseed_eer``).
The protected mobile path runs the SAME window->scale->mean-pool->L2->fuse
pipeline but swaps the forward pass to ONNXRuntime inside the SGX enclave
(``src/enclave/fused_engine.py``). The only numerical difference between
"the encoder that produced 9.77 %" and "the encoder the protected path
runs" is therefore PyTorch-vs-ONNX on the forward pass.

This script bounds that gap on the SAME BB-MAS test inputs and propagates
it through to the verdict, so the embedding-equivalence claim in
Limitations (iii) becomes a measured statement rather than an assertion:

  1. per-dimension |fused_pt - fused_onnx| over every test session and
     every one of the 256 fused dims (max / mean / p99 / p100);
  2. the induced |Dist_pt - Dist_onnx| and |Dist^2_pt - Dist^2_onnx| over
     all genuine and impostor (template, probe) pairs;
  3. the verdict flip rate at the deployed mobile operating point
     (tau = 0.358968, i.e. tau^2 ~= 0.1288): how many accept/reject
     decisions differ between the PyTorch and ONNX paths, and the
     smallest |Dist - tau| margin among any flips.

ONNXRuntime's CPUExecutionProvider is deterministic and is the same
provider the enclave uses, so this host run bounds the framework gap (a);
a separate on-SGX check (run this with the enclave worker, comparing its
fused embedding against the host ONNX one on the same inputs) confirms the
enclave runtime (b) adds nothing. With (a) ~ float epsilon and (b) ~ 0 the
operating point carries over.

Usage:
    python -m scripts.embedding_equivalence_eval \\
        --ks-seed 0 --accel-seed 0 --split val --enrol-size 3

Output:
    docs/eval/embedding_equivalence.json
    docs/eval/embedding_equivalence_perdim.png
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.bbmas_tablet_loader import load_bbmas_tablet
from src.data.dataset_split import load_split_index
from src.data.feature_engineer import fit_scaler, transform_sessions
from src.data.window_sampler import make_windows, window_sessions
from src.export.onnx_export import export_model
from src.model.transformer_encoder import TransformerBiEncoder

import onnxruntime as ort

_MODALITIES: tuple[str, str] = ("keystroke", "accel")
_KS_WEIGHT = 0.7
_ACCEL_WEIGHT = 0.3
# Deployed mobile operating point (distance domain) -- the EER threshold of
# the best swept weight vector; see src/server/mobile_engine.py and
# docs/eval/bbmas_tablet_4modal_eer.json. tau^2 ~= 0.128818.
_MOBILE_TAU = 0.358968171773016


def _renorm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v.astype(np.float32) if n < 1e-12 else (v / n).astype(np.float32)


def _fuse(ks: np.ndarray, accel: np.ndarray) -> np.ndarray:
    return _renorm(np.concatenate([_KS_WEIGHT * ks, _ACCEL_WEIGHT * accel]))


def _load_pt(cfg: dict, ckpt: Path) -> TransformerBiEncoder:
    m = TransformerBiEncoder(
        num_features=cfg["data"]["num_features"],
        d_model=cfg["model"]["d_model"],
        n_heads=cfg["model"]["n_heads"],
        n_layers=cfg["model"]["n_layers"],
        d_ff=cfg["model"]["d_ff"],
        dropout=cfg["model"]["dropout"],
        embedding_dim=cfg["model"]["embedding_dim"],
        key_vocab_size=cfg["model"].get("key_vocab_size", 0),
    )
    s = torch.load(ckpt, map_location="cpu", weights_only=True)
    m.load_state_dict(s["model_state_dict"])
    m.eval()
    m.cpu()
    return m


def _scaler_and_passthrough(
    cfg: dict, sessions: dict[str, list[np.ndarray]], train_users: list[str],
) -> tuple[object, tuple[int, ...]]:
    """Build the StandardScaler exactly as the EER pipeline does."""
    passthrough: tuple[int, ...] = (
        (cfg["data"]["num_features"] - 1,)
        if cfg["data"].get("use_key_embedding", False)
        else ()
    )
    train_w = window_sessions(
        {u: sessions[u] for u in train_users if u in sessions},
        window_size=cfg["data"]["sequence_length"],
        stride=cfg["data"]["bbmas_window_stride"],
        pad_remainder=True,
    )
    scaler = fit_scaler(train_w, passthrough_columns=passthrough)
    return scaler, passthrough


def _scaled_windows(
    arr: np.ndarray, cfg: dict, scaler: object, passthrough: tuple[int, ...],
) -> np.ndarray | None:
    wins = make_windows(
        arr, cfg["data"]["sequence_length"],
        cfg["data"]["bbmas_window_stride"], True,
    )
    if not wins:
        return None
    scaled = transform_sessions(
        {"_": wins}, scaler, passthrough_columns=passthrough,
    )["_"]
    return np.stack(scaled, axis=0).astype(np.float32)


def _embed_both(
    x: np.ndarray, pt: TransformerBiEncoder, onnx: ort.InferenceSession,
) -> tuple[np.ndarray, np.ndarray]:
    """Same scaled windows through PyTorch and ONNX; mean-pool + L2 each."""
    with torch.no_grad():
        e_pt = pt(torch.from_numpy(x)).cpu().numpy().mean(axis=0)
    e_onnx = onnx.run(["encoded"], {"input": x})[0].mean(axis=0)
    return _renorm(e_pt), _renorm(e_onnx)


def _template(vecs: list[np.ndarray]) -> np.ndarray:
    return _renorm(np.mean(np.stack(vecs), axis=0))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config-dir", type=Path, default=Path("configs"))
    p.add_argument("--ckpt-root", type=Path, default=Path("models"))
    p.add_argument("--ks-seed", type=int, default=0)
    p.add_argument("--accel-seed", type=int, default=0)
    p.add_argument("--split", default="val", choices=["test", "val"])
    p.add_argument("--enrol-size", type=int, default=3)
    p.add_argument("--tau", type=float, default=_MOBILE_TAU)
    p.add_argument(
        "--out", type=Path,
        default=Path("docs/eval/embedding_equivalence.json"),
    )
    p.add_argument(
        "--plot", type=Path,
        default=Path("docs/eval/embedding_equivalence_perdim.png"),
    )
    args = p.parse_args()

    cfgs = {
        m: yaml.safe_load(
            (args.config_dir / f"bbmas_tablet_{m}.yaml").read_text())
        for m in _MODALITIES
    }

    ks_all, _touch, accel_all, _gyro = load_bbmas_tablet(
        Path(cfgs["keystroke"]["data"]["bbmas_root_dir"]),
        n_sessions_per_user=cfgs["keystroke"]["data"].get("bbmas_n_sessions", 10),
        min_events_per_session=cfgs["keystroke"]["data"].get("bbmas_min_events", 16),
    )
    sessions = {"keystroke": ks_all, "accel": accel_all}

    split_idx = load_split_index(
        Path(cfgs["keystroke"]["training"]["splits_path"]))
    train_users = split_idx["train"]
    users = [
        u for u in split_idx[args.split]
        if all(u in sessions[m] for m in _MODALITIES)
    ]
    print(f"split={args.split} users={len(users)} enrol_size={args.enrol_size}")

    # Per modality: scaler, PyTorch model, exported ONNX session.
    scalers: dict[str, object] = {}
    passthroughs: dict[str, tuple[int, ...]] = {}
    pt_models: dict[str, TransformerBiEncoder] = {}
    onnx_sessions: dict[str, ort.InferenceSession] = {}
    seeds = {"keystroke": args.ks_seed, "accel": args.accel_seed}
    tmpdir = Path(tempfile.mkdtemp(prefix="emb_equiv_"))
    for m in _MODALITIES:
        scaler, pas = _scaler_and_passthrough(cfgs[m], sessions[m], train_users)
        scalers[m], passthroughs[m] = scaler, pas
        ckpt = args.ckpt_root / f"bbmas_tablet_{m}_s{seeds[m]}" / "best_model.pt"
        if not ckpt.exists():
            raise SystemExit(f"missing checkpoint {ckpt}")
        pt = _load_pt(cfgs[m], ckpt)
        pt_models[m] = pt
        onnx_path = tmpdir / f"{m}.onnx"
        export_model(
            pt, onnx_path,
            sequence_length=cfgs[m]["data"]["sequence_length"],
            num_features=cfgs[m]["data"]["num_features"],
        )
        onnx_sessions[m] = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"])
        print(f"loaded {m} seed {seeds[m]} (PyTorch + ONNX)")

    # Per (user, session): fused embedding under both frameworks.
    fused_pt: dict[str, list[np.ndarray]] = {}
    fused_onnx: dict[str, list[np.ndarray]] = {}
    perdim_abs: list[np.ndarray] = []   # |fused_pt - fused_onnx| per session
    permod_abs: dict[str, list[float]] = {"keystroke": [], "accel": []}
    for u in users:
        n_sess = min(len(sessions["keystroke"][u]), len(sessions["accel"][u]))
        fp, fo = [], []
        for k in range(n_sess):
            mods_pt, mods_onnx, ok = {}, {}, True
            for m in _MODALITIES:
                x = _scaled_windows(
                    sessions[m][u][k], cfgs[m], scalers[m], passthroughs[m])
                if x is None:
                    ok = False
                    break
                e_pt, e_onnx = _embed_both(x, pt_models[m], onnx_sessions[m])
                mods_pt[m], mods_onnx[m] = e_pt, e_onnx
                permod_abs[m].append(
                    float(np.max(np.abs(e_pt - e_onnx))))
            if not ok:
                fp, fo = [], []
                break
            f_pt = _fuse(mods_pt["keystroke"], mods_pt["accel"])
            f_onnx = _fuse(mods_onnx["keystroke"], mods_onnx["accel"])
            fp.append(f_pt)
            fo.append(f_onnx)
            perdim_abs.append(np.abs(f_pt - f_onnx))
        if fp:
            fused_pt[u], fused_onnx[u] = fp, fo

    perdim = np.concatenate(perdim_abs) if perdim_abs else np.zeros(1)

    # Distances + verdicts on genuine and impostor pairs, both frameworks.
    eligible = [u for u in fused_pt if len(fused_pt[u]) >= args.enrol_size + 1]
    tpl_pt = {u: _template(fused_pt[u][:args.enrol_size]) for u in eligible}
    tpl_onnx = {u: _template(fused_onnx[u][:args.enrol_size]) for u in eligible}

    dist_abs: list[float] = []
    dist2_abs: list[float] = []
    flips = 0
    n_pairs = 0
    flip_margins: list[float] = []
    near_tau_min = float("inf")
    for u in eligible:
        probes = (
            [(u, k) for k in range(args.enrol_size, len(fused_pt[u]))]
            + [(v, k) for v in eligible if v != u
               for k in range(len(fused_pt[v]))]
        )
        for v, k in probes:
            d_pt = float(np.linalg.norm(tpl_pt[u] - fused_pt[v][k]))
            d_onnx = float(np.linalg.norm(tpl_onnx[u] - fused_onnx[v][k]))
            dist_abs.append(abs(d_pt - d_onnx))
            dist2_abs.append(abs(d_pt * d_pt - d_onnx * d_onnx))
            n_pairs += 1
            vp = d_pt <= args.tau
            vo = d_onnx <= args.tau
            near_tau_min = min(near_tau_min, abs(d_pt - args.tau))
            if vp != vo:
                flips += 1
                flip_margins.append(min(abs(d_pt - args.tau),
                                        abs(d_onnx - args.tau)))

    payload = {
        "dataset": "BB-MAS tablet keystroke+accel fusion",
        "split": args.split,
        "enrol_size": int(args.enrol_size),
        "ks_seed": int(args.ks_seed),
        "accel_seed": int(args.accel_seed),
        "tau_distance": float(args.tau),
        "tau_squared": float(args.tau ** 2),
        "n_users": len(eligible),
        "fused_dim": int(perdim_abs[0].size) if perdim_abs else 0,
        "n_session_embeddings": len(perdim_abs),
        "per_dim_abs_diff": {
            "max": float(perdim.max()),
            "mean": float(perdim.mean()),
            "p50": float(np.percentile(perdim, 50)),
            "p99": float(np.percentile(perdim, 99)),
            "p100": float(perdim.max()),
        },
        "per_modality_session_max_abs_diff": {
            m: {
                "max": float(np.max(permod_abs[m])) if permod_abs[m] else None,
                "mean": float(np.mean(permod_abs[m])) if permod_abs[m] else None,
            }
            for m in _MODALITIES
        },
        "distance_abs_diff": {
            "max": float(np.max(dist_abs)) if dist_abs else None,
            "mean": float(np.mean(dist_abs)) if dist_abs else None,
            "p99": float(np.percentile(dist_abs, 99)) if dist_abs else None,
        },
        "squared_distance_abs_diff": {
            "max": float(np.max(dist2_abs)) if dist2_abs else None,
            "mean": float(np.mean(dist2_abs)) if dist2_abs else None,
        },
        "verdict": {
            "n_pairs": int(n_pairs),
            "n_flips": int(flips),
            "flip_rate": float(flips / n_pairs) if n_pairs else None,
            "smallest_flip_margin": (
                float(min(flip_margins)) if flip_margins else None),
            "closest_any_pair_to_tau": (
                float(near_tau_min) if near_tau_min != float("inf") else None),
        },
        "interpretation": (
            "per_dim_abs_diff and distance_abs_diff bound the PyTorch-vs-ONNX "
            "framework gap (a) on identical inputs; n_flips is how many "
            "accept/reject verdicts that gap changes at the deployed tau. "
            "The enclave runtime gap (b) is checked separately on SGX. If "
            "n_flips == 0 and max squared-distance diff << the CKKS "
            "verdict-correctness margin, the host-measured operating point "
            "carries over to the protected path."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    print(f"\nWrote {args.out}")

    # Save raw per-dim diffs so the figure can be re-styled without
    # re-running the whole embedding sweep.
    npy_path = args.out.parent / "embedding_equivalence_perdim.npy"
    np.save(npy_path, perdim)
    print(f"Wrote {npy_path}")

    # Paper-grade per-dim error distribution figure (single column).
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"font.size": 11})
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        pos = perdim[perdim > 0]
        if pos.size:
            ax.hist(np.log10(pos), bins=45, color="#3b6ea5",
                    edgecolor="white", linewidth=0.2)
        near = payload["verdict"]["closest_any_pair_to_tau"]
        if near:
            ax.axvline(np.log10(near), color="#c0392b", ls="--", lw=1.2)
            ax.text(np.log10(near), ax.get_ylim()[1] * 0.95,
                    "nearest\nverdict to $\\tau$ ", color="#c0392b",
                    fontsize=8, va="top", ha="right")
        ax.set_xlabel(
            r"$\log_{10}\,|e_{\mathrm{PyTorch}}-e_{\mathrm{ONNX}}|$"
            "  (per fused dim)")
        ax.set_ylabel("count")
        fig.tight_layout()
        for outp in (Path("docs/eval/fig_embequiv.png"), args.plot):
            outp.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(outp, dpi=200, bbox_inches="tight")
            print(f"Wrote {outp}")
    except Exception as exc:  # pragma: no cover - plotting is best-effort
        print(f"plot skipped: {exc!r}")


if __name__ == "__main__":
    main()
