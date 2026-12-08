"""Evaluate trained Transformer Bi-encoder on the held-out TEST split.

Loads the subject-disjoint split index produced by train.py and runs
verification metrics only on the test users — the model never saw any
of these subjects during training.

Outputs:
    docs/eval/distance_hist.png
    docs/eval/roc_curve.png
    docs/eval/metrics.json
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.data.aalto_loader import load_aalto
from src.data.cmu_loader import download_cmu_dataset, parse_cmu_sessions
from src.data.dataset_split import load_split_index
from src.data.feature_engineer import fit_scaler, transform_sessions
from src.data.mouse_loader import load_balabit, load_sapimouse
from src.data.window_sampler import window_sessions
from src.eval.metrics import (
    build_pair_distances,
    compute_eer,
    compute_roc,
    embed_all_sessions,
    rank1_accuracy,
)
from src.model.transformer_encoder import TransformerBiEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best_model.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/eval"))
    parser.add_argument("--split", choices=["test", "val", "train"], default="test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    dataset_name = cfg["data"].get("dataset", "cmu")
    if dataset_name == "cmu":
        csv_path = download_cmu_dataset(cfg["data"]["cmu_cache_dir"])
        sessions_raw = parse_cmu_sessions(csv_path)
    elif dataset_name == "aalto":
        from pathlib import Path as _Path
        files_dir = _Path(cfg["data"]["aalto_files_dir"])
        use_key_emb = cfg["data"].get("use_key_embedding", False)
        sessions_raw = load_aalto(
            files_dir,
            max_users=cfg["data"].get("aalto_max_users"),
            min_sections_per_user=cfg["data"].get("aalto_min_sections_per_user", 5),
            seed=cfg["training"].get("split_seed", 42),
            key_id_passthrough=use_key_emb,
        )
        sessions_raw = window_sessions(
            sessions_raw,
            window_size=cfg["data"]["sequence_length"],
            stride=cfg["data"]["aalto_window_stride"],
            pad_remainder=cfg["data"].get("aalto_pad_remainder", True),
        )
    elif dataset_name == "sapimouse":
        from pathlib import Path as _Path
        sessions_raw = load_sapimouse(
            _Path(cfg["data"]["mouse_root_dir"]),
            max_users=cfg["data"].get("mouse_max_users"),
            min_actions_per_user=cfg["data"].get("mouse_min_actions_per_user", 1),
            action_gap_ms=cfg["data"].get("mouse_action_gap_ms", 500.0),
            min_action_events=cfg["data"].get("mouse_min_action_events", 16),
            seed=cfg["training"].get("split_seed", 42),
        )
        sessions_raw = window_sessions(
            sessions_raw,
            window_size=cfg["data"]["sequence_length"],
            stride=cfg["data"]["mouse_window_stride"],
            pad_remainder=cfg["data"].get("mouse_pad_remainder", True),
        )
    elif dataset_name == "balabit":
        from pathlib import Path as _Path
        sessions_raw = load_balabit(
            _Path(cfg["data"]["mouse_root_dir"]),
            split=cfg["data"].get("balabit_split", "training_files"),
            max_users=cfg["data"].get("mouse_max_users"),
            min_actions_per_user=cfg["data"].get("mouse_min_actions_per_user", 1),
            action_gap_ms=cfg["data"].get("mouse_action_gap_ms", 1000.0),
            min_action_events=cfg["data"].get("mouse_min_action_events", 16),
            seed=cfg["training"].get("split_seed", 42),
        )
        sessions_raw = window_sessions(
            sessions_raw,
            window_size=cfg["data"]["sequence_length"],
            stride=cfg["data"]["mouse_window_stride"],
            pad_remainder=cfg["data"].get("mouse_pad_remainder", True),
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name!r}")
    min_samples = cfg["training"]["min_samples_per_user"]
    sessions_raw = {
        uid: s for uid, s in sessions_raw.items() if len(s) >= min_samples
    }

    splits_path = Path(cfg["training"]["splits_path"])
    if not splits_path.exists():
        raise FileNotFoundError(
            f"splits.json not found at {splits_path}. Run scripts/train.py first."
        )
    split_idx = load_split_index(splits_path)
    train_users = split_idx["train"]
    target_users = split_idx[args.split]
    print(f"Evaluating on {args.split} split: {len(target_users)} users")

    # Refit scaler on TRAIN only, then transform target split
    train_raw = {u: sessions_raw[u] for u in train_users}
    target_raw = {u: sessions_raw[u] for u in target_users}
    passthrough_cols = (
        (cfg["data"]["num_features"] - 1,)
        if cfg["data"].get("use_key_embedding", False)
        else ()
    )
    scaler = fit_scaler(train_raw, passthrough_columns=passthrough_cols)
    target_sessions = transform_sessions(target_raw, scaler, passthrough_columns=passthrough_cols)

    model = TransformerBiEncoder(
        num_features=cfg["data"]["num_features"],
        d_model=cfg["model"]["d_model"],
        n_heads=cfg["model"]["n_heads"],
        n_layers=cfg["model"]["n_layers"],
        d_ff=cfg["model"]["d_ff"],
        dropout=cfg["model"]["dropout"],
        embedding_dim=cfg["model"]["embedding_dim"],
        key_vocab_size=cfg["model"].get("key_vocab_size", 0),
    ).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    seq_len = cfg["data"]["sequence_length"]
    embeddings = embed_all_sessions(model, target_sessions, seq_len, device)
    genuine, impostor = build_pair_distances(embeddings)
    total_sessions = sum(len(s) for s in target_sessions.values())

    print(f"Sessions: {total_sessions}")
    print(f"Genuine pairs: {len(genuine):,}")
    print(f"Impostor pairs: {len(impostor):,}")
    print(f"Genuine mean={genuine.mean():.4f} std={genuine.std():.4f}")
    print(f"Impostor mean={impostor.mean():.4f} std={impostor.std():.4f}")

    eer, eer_thr = compute_eer(genuine, impostor)
    fpr, tpr, auc = compute_roc(genuine, impostor)
    correct, total = rank1_accuracy(embeddings)
    rank1 = (correct / total) if total else 0.0
    print(f"EER: {eer*100:.2f}% (threshold={eer_thr:.4f})")
    print(f"ROC AUC: {auc:.4f}")
    print(f"Rank-1: {rank1*100:.2f}% ({correct}/{total})")

    # Plots
    plt.figure(figsize=(7, 4.5))
    plt.hist(genuine, bins=60, alpha=0.6, label="Genuine (same user)", color="#2c7fb8")
    plt.hist(impostor, bins=60, alpha=0.6, label="Impostor (diff user)", color="#d95f0e")
    plt.axvline(eer_thr, color="black", linestyle="--", linewidth=1,
                label=f"EER threshold = {eer_thr:.3f}")
    plt.xlabel("L2 distance between embeddings")
    plt.ylabel("Count")
    plt.title(f"Distance distribution ({args.split} split, subject-disjoint)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out_dir / "distance_hist.png", dpi=150)
    plt.close()

    plt.figure(figsize=(5.5, 5.5))
    plt.plot(fpr, tpr, color="#2c7fb8", linewidth=2, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    plt.scatter([fpr[np.argmin(np.abs(fpr - (1 - tpr)))]],
                [tpr[np.argmin(np.abs(fpr - (1 - tpr)))]],
                color="red", zorder=5, label=f"EER = {eer*100:.2f}%")
    plt.xlabel("False Accept Rate (FAR)")
    plt.ylabel("True Accept Rate (1 - FRR)")
    plt.title(f"ROC curve ({args.split} split, subject-disjoint)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(args.out_dir / "roc_curve.png", dpi=150)
    plt.close()

    metrics = {
        "split": args.split,
        "num_users": len(target_users),
        "num_sessions_total": int(total_sessions),
        "num_genuine_pairs": int(len(genuine)),
        "num_impostor_pairs": int(len(impostor)),
        "model_parameters": int(total_params),
        "genuine_distance_mean": float(genuine.mean()),
        "genuine_distance_std": float(genuine.std()),
        "impostor_distance_mean": float(impostor.mean()),
        "impostor_distance_std": float(impostor.std()),
        "eer_percent": eer * 100,
        "eer_threshold": eer_thr,
        "roc_auc": auc,
        "rank1_accuracy_percent": rank1 * 100,
    }
    with open(args.out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved: {args.out_dir}/distance_hist.png")
    print(f"Saved: {args.out_dir}/roc_curve.png")
    print(f"Saved: {args.out_dir}/metrics.json")


if __name__ == "__main__":
    main()
