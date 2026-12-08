"""Export a BB-MAS tablet modality encoder for the mobile fused path.

Produces, in models/bbmas_tablet_<modality>_s0/:
  encoder.onnx (+ encoder.onnx.data)   L2-normalised encoder, ONNX
  scaler.pkl                           MinMaxScaler bundle the mobile
                                       engine's _load_modality reads

The scaler is fit on the exact train-user split the checkpoint saw
(docs/eval/bbmas_tablet_splits.json), windowed the way training did.
ONNX parity vs the PyTorch checkpoint is verified before writing.

Mirrors scripts/export_for_deploy.py (Aalto) and
scripts/export_bbmas_tablet_scalers.py, but for any BB-MAS tablet
modality and including the ONNX export the mobile 4-modal path needs.

Usage:
    python -m scripts.export_bbmas_tablet_deploy --modality touch
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import torch
import yaml

from src.data.bbmas_tablet_loader import load_bbmas_tablet
from src.data.hmog_loader import load_hmog
from src.data.dataset_split import load_split_index
from src.data.feature_engineer import fit_scaler
from src.data.window_sampler import window_sessions
from src.export.onnx_export import export_model, verify_onnx_parity
from src.model.transformer_encoder import TransformerBiEncoder

_MODALITY_INDEX = {"keystroke": 0, "touch": 1, "accel": 2, "gyro": 3}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--modality", required=True, choices=sorted(_MODALITY_INDEX))
    p.add_argument("--dataset", default="bbmas_tablet", choices=["bbmas_tablet", "hmog"])
    p.add_argument("--config-dir", type=Path, default=Path("configs"))
    p.add_argument("--ckpt-root", type=Path, default=Path("models"))
    p.add_argument("--atol", type=float, default=1e-5)
    args = p.parse_args()

    m = args.modality
    prefix = args.dataset
    cfg = yaml.safe_load((args.config_dir / f"{prefix}_{m}.yaml").read_text())
    run_dir = args.ckpt_root / f"{prefix}_{m}_s0"
    ckpt = run_dir / "best_model.pt"
    onnx_path = run_dir / "encoder.onnx"
    scaler_path = run_dir / "scaler.pkl"
    if not ckpt.is_file():
        raise SystemExit(f"missing checkpoint: {ckpt}")

    seq_len = cfg["data"]["sequence_length"]
    stride = cfg["data"]["bbmas_window_stride"]
    pad_remainder = cfg["data"].get("bbmas_pad_remainder", True)
    num_features = cfg["data"]["num_features"]
    use_key_emb = cfg["data"].get("use_key_embedding", False)
    passthrough = (num_features - 1,) if use_key_emb else ()

    # Fit the scaler on the SAME train users the checkpoint saw.
    kd = cfg["data"]
    if prefix == "hmog":
        all_by_modality = load_hmog(
            Path(kd["bbmas_root_dir"]),
            n_sessions_per_user=kd.get("bbmas_n_sessions", 24),
            min_events_per_session=kd.get("bbmas_min_events", 16),
            task_filter=kd.get("hmog_task_filter", "writing"),
            touch_source=kd.get("hmog_touch_source", "TouchEvent"),
            imu_decimate=kd.get("hmog_imu_decimate", 4),
            min_imu_events=kd.get("hmog_min_imu_events", 200),
        )
    else:
        all_by_modality = load_bbmas_tablet(
            Path(kd["bbmas_root_dir"]),
            n_sessions_per_user=kd.get("bbmas_n_sessions", 10),
            min_events_per_session=kd.get("bbmas_min_events", 16),
        )
    sessions = all_by_modality[_MODALITY_INDEX[m]]
    split_idx = load_split_index(Path(cfg["training"]["splits_path"]))
    train_users = split_idx["train"]
    train_w = window_sessions(
        {u: sessions[u] for u in train_users if u in sessions},
        window_size=seq_len, stride=stride, pad_remainder=pad_remainder,
    )
    scaler = fit_scaler(train_w, passthrough_columns=passthrough,
                        clip_percentile=cfg["data"].get("scaler_clip_percentile"))
    joblib.dump({
        "scaler": scaler,
        "passthrough_columns": passthrough,
        "num_features": num_features,
        "sequence_length": seq_len,
        "stride": stride,
        "pad_remainder": pad_remainder,
    }, scaler_path)
    print(f"[{m}] wrote scaler bundle -> {scaler_path}")

    model = TransformerBiEncoder(
        num_features=num_features,
        d_model=cfg["model"]["d_model"],
        n_heads=cfg["model"]["n_heads"],
        n_layers=cfg["model"]["n_layers"],
        d_ff=cfg["model"]["d_ff"],
        dropout=cfg["model"]["dropout"],
        embedding_dim=cfg["model"]["embedding_dim"],
        key_vocab_size=cfg["model"].get("key_vocab_size", 0),
    )
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    export_model(model, onnx_path, sequence_length=seq_len, num_features=num_features)
    print(f"[{m}] wrote ONNX -> {onnx_path}")

    result = verify_onnx_parity(
        model, onnx_path, sequence_length=seq_len, num_features=num_features,
        atol=args.atol,
    )
    print(f"[{m}] parity max_abs_diff={result['max_abs_diff']:.3e} "
          f"mean={result['mean_abs_diff']:.3e} passed={result['passed']}")
    if not result["passed"]:
        raise SystemExit(f"[{m}] ONNX parity FAILED (> atol {args.atol})")
    print(f"[{m}] OK")


if __name__ == "__main__":
    main()
