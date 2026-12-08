"""Export a trained checkpoint for deployment.

Produces two files inside the run's checkpoint directory:

    transformer_biencoder.onnx   ONNX export of the L2-normalised encoder
    scaler.pkl                   Joblib pickle of the MinMaxScaler that was
                                 fit on the training split

The pipeline up to `fit_scaler` is replayed identically to what
`scripts.train` did, so the resulting scaler matches the one the model
was trained against. ONNX parity vs. the source PyTorch checkpoint is
verified before the files are written; a max abs diff threshold can be
relaxed via `--atol`.

Usage:
    python -m scripts.export_for_deploy \\
        --config configs/aalto_supcon_20000u_T0p05_keyemb.yaml \\
        --checkpoint models/aalto_supcon_20000u_T0p05_keyemb_ms_s0/best_model.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import torch
import yaml

from src.data.aalto_loader import load_aalto
from src.data.dataset_split import load_split_index, split_sessions
from src.data.feature_engineer import fit_scaler
from src.data.window_sampler import window_sessions
from src.export.onnx_export import export_model, verify_onnx_parity
from src.model.transformer_encoder import TransformerBiEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to best_model.pt produced by training")
    parser.add_argument("--atol", type=float, default=1e-5,
                        help="Max absolute diff allowed in PyTorch vs ONNX parity check")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Override output directory; defaults to checkpoint's parent")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_dir = args.out_dir if args.out_dir is not None else args.checkpoint.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "transformer_biencoder.onnx"
    scaler_path = out_dir / "scaler.pkl"

    print(f"Config:     {args.config}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Output:     {out_dir}")

    dataset_name = cfg["data"].get("dataset", "cmu")
    if dataset_name != "aalto":
        raise ValueError(
            f"Only aalto deployment export is supported (got dataset={dataset_name!r})"
        )

    use_key_emb = cfg["data"].get("use_key_embedding", False)
    files_dir = Path(cfg["data"]["aalto_files_dir"])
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
    min_samples = cfg["training"]["min_samples_per_user"]
    sessions_raw = {
        uid: s for uid, s in sessions_raw.items() if len(s) >= min_samples
    }
    print(f"Users after min_samples filter: {len(sessions_raw)}")

    # Prefer the persisted split index so the scaler is fit on exactly the
    # same train users as the checkpoint saw. Fall back to re-splitting
    # with the same seed if the split index is not on disk.
    splits_path = Path(cfg["training"]["splits_path"])
    if splits_path.exists():
        split_idx = load_split_index(splits_path)
        train_users = split_idx["train"]
        train_raw = {u: sessions_raw[u] for u in train_users if u in sessions_raw}
        print(f"Loaded existing split index from {splits_path}")
    else:
        train_raw, _val_raw, _test_raw, _split_idx = split_sessions(
            sessions_raw,
            train_ratio=cfg["training"]["train_ratio"],
            val_ratio=cfg["training"]["val_ratio"],
            seed=cfg["training"]["split_seed"],
        )
        print(f"Re-computed split with seed={cfg['training']['split_seed']}")
    print(f"Train users for scaler fit: {len(train_raw)}")

    passthrough_cols = (
        (cfg["data"]["num_features"] - 1,) if use_key_emb else ()
    )
    clip_pct = cfg["data"].get("scaler_clip_percentile")
    scaler = fit_scaler(
        train_raw, passthrough_columns=passthrough_cols, clip_percentile=clip_pct,
    )
    joblib.dump({
        "scaler": scaler,
        "passthrough_columns": passthrough_cols,
        "num_features": cfg["data"]["num_features"],
        "sequence_length": cfg["data"]["sequence_length"],
        "scaler_clip_percentile": clip_pct,
    }, scaler_path)
    print(f"Saved scaler bundle to {scaler_path}")

    model = TransformerBiEncoder(
        num_features=cfg["data"]["num_features"],
        d_model=cfg["model"]["d_model"],
        n_heads=cfg["model"]["n_heads"],
        n_layers=cfg["model"]["n_layers"],
        d_ff=cfg["model"]["d_ff"],
        dropout=cfg["model"]["dropout"],
        embedding_dim=cfg["model"]["embedding_dim"],
        key_vocab_size=cfg["model"].get("key_vocab_size", 0),
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    export_model(
        model,
        onnx_path,
        sequence_length=cfg["data"]["sequence_length"],
        num_features=cfg["data"]["num_features"],
    )
    print(f"Wrote ONNX to {onnx_path}")

    result = verify_onnx_parity(
        model,
        onnx_path,
        sequence_length=cfg["data"]["sequence_length"],
        num_features=cfg["data"]["num_features"],
        atol=args.atol,
    )
    print("Parity check:")
    print(f"  max_abs_diff = {result['max_abs_diff']:.3e}")
    print(f"  mean_abs_diff = {result['mean_abs_diff']:.3e}")
    print(f"  pt sample norms  = {result['pt_norms']}")
    print(f"  ort sample norms = {result['ort_norms']}")
    if not result["passed"]:
        raise SystemExit(
            f"Parity check FAILED: max_abs_diff {result['max_abs_diff']:.3e} > atol {args.atol}"
        )
    print("Parity check PASSED.")


if __name__ == "__main__":
    main()
