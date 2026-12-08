"""Plot the HMOG paper DET curve from dumped genuine/impostor distance pools.

HMOG counterpart of ``scripts/plot_det_curve.py`` (which renders the BB-MAS
figure). Reads the ``.npz`` files written by ``hmog_det_dump.py`` (real
genuine/impostor L2 distances, no fabrication) and renders a Detection Error
Tradeoff curve on standard probit (normal-deviate) DET axes with the Equal
Error Rate operating point of each path marked.

Two paths, both on the HMOG TEST split, enrol_size=3:
  - Four-modal equal-weight fusion (keystroke+touch+accel+gyro, 0.25 each);
  - Keystroke-only (solo).

Score / accept-rule convention is identical to ``src.eval.metrics`` and to
``scripts.plot_det_curve``: a probe is ACCEPTED when its distance to the
template is <= threshold, so
    FAR(tau) = P(impostor_distance <= tau)
    FRR(tau) = P(genuine_distance  > tau).

Run:
    python -m scripts.plot_det_curve_hmog
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from src.eval.metrics import compute_eer


def _far_frr_curve(
    genuine: np.ndarray, impostor: np.ndarray, num: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    """FAR and FRR as functions of a swept distance threshold.

    Same accept rule as ``compute_eer``: accept when distance <= tau.
    """
    lo = float(min(genuine.min(), impostor.min()))
    hi = float(max(genuine.max(), impostor.max()))
    taus = np.linspace(lo, hi, num)
    far = np.array([(impostor <= t).mean() for t in taus])
    frr = np.array([(genuine > t).mean() for t in taus])
    return far, frr


def _probit(x: np.ndarray) -> np.ndarray:
    """Normal-deviate (probit) transform used for DET axes."""
    eps = 1e-6
    return norm.ppf(np.clip(x, eps, 1.0 - eps))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--score-dir", type=Path, default=Path("docs/eval"))
    p.add_argument("--out", type=Path, default=Path("docs/eval/fig_det_hmog.png"))
    args = p.parse_args()

    paths = [
        {
            "npz": args.score_dir / "det_scores_hmog_fourmodal.npz",
            "label": "Four-modal fusion (ks+touch+accel+gyro)",
            "color": "#3b6ea5",
            "ls": "-",
        },
        {
            "npz": args.score_dir / "det_scores_hmog_keystroke.npz",
            "label": "Keystroke-only",
            "color": "#c0392b",
            "ls": "--",
        },
    ]

    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(figsize=(3.5, 2.5))

    # Tick positions in probability space, drawn on the probit axis.
    ticks = np.array([0.01, 0.02, 0.05, 0.10, 0.20, 0.40])
    tick_labels = ["1", "2", "5", "10", "20", "40"]

    plotted = []
    for cfg in paths:
        if not cfg["npz"].exists():
            print(f"skip (missing): {cfg['npz']}")
            continue
        d = np.load(cfg["npz"], allow_pickle=True)
        g = np.asarray(d["genuine"], dtype=float)
        i = np.asarray(d["impostor"], dtype=float)
        far, frr = _far_frr_curve(g, i)
        eer, _ = compute_eer(g, i)

        # Keep the monotone region with both rates in the plotted window.
        m = (far > 0) & (frr > 0) & (far < 1) & (frr < 1)
        ax.plot(
            _probit(far[m]), _probit(frr[m]),
            color=cfg["color"], ls=cfg["ls"], lw=1.4,
            label=f"{cfg['label']}: {eer * 100:.2f}% EER",
        )
        # EER operating point sits on the diagonal at (eer, eer).
        ax.plot(
            _probit(np.array([eer])), _probit(np.array([eer])),
            marker="o", ms=4.5, color=cfg["color"],
            markeredgecolor="white", markeredgewidth=0.6, zorder=5,
        )
        plotted.append(cfg["label"])
        print(f"plotted {cfg['label']}: EER={eer * 100:.4f}%  "
              f"g={g.size} i={i.size}")

    if not plotted:
        raise SystemExit("No score files found; run hmog_det_dump.py first.")

    # Light EER diagonal (FAR == FRR) for reference.
    diag = _probit(ticks)
    ax.plot(diag, diag, color="0.7", lw=0.8, ls=":", zorder=0)

    ax.set_xticks(_probit(ticks))
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(_probit(ticks))
    ax.set_yticklabels(tick_labels)
    lo = _probit(np.array([0.008]))[0]
    hi = _probit(np.array([0.45]))[0]
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("False Accept Rate (%)")
    ax.set_ylabel("False Reject Rate (%)")
    ax.legend(fontsize=6.5, loc="lower left", frameon=False,
              handlelength=1.6, borderaxespad=0.3)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
