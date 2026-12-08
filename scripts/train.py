"""Train Transformer Bi-encoder on CMU Keystroke with subject-disjoint split.

Per-epoch train and val loss are written to a CSV. Every
`training.eer_eval_every` epochs the val EER is also computed
(skipped when set to 0). Best checkpoint is selected on val EER if
available, otherwise on val loss.
"""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.aalto_loader import load_aalto
from src.data.bbmas_loader import load_bbmas
from src.data.bbmas_tablet_loader import load_bbmas_tablet
from src.data.cmu_loader import download_cmu_dataset, parse_cmu_sessions
from src.data.hmog_loader import load_hmog
from src.data.dataset_split import save_split_index, split_sessions
from src.data.kmt_loader import load_kmt
from src.data.mouse_loader import load_balabit, load_sapimouse
from src.data.window_sampler import window_sessions
from src.data.feature_engineer import fit_scaler, transform_sessions
from src.eval.metrics import evaluate_verification
from src.export.onnx_export import export_model
from src.model.trainer import Trainer
from src.model.transformer_encoder import TransformerBiEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("models"))
    parser.add_argument("--log-csv", type=Path, default=None,
                        help="Override training_log path")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Subdirectory name under ckpt-dir for this run")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override epochs from config")
    parser.add_argument("--no-onnx", action="store_true",
                        help="Skip ONNX export at the end")
    parser.add_argument("--seed", type=int, default=None,
                        help="Set seed for torch / numpy / random for reproducibility")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Resume from a resume_state.pt saved by a prior run")
    parser.add_argument("--save-every-epoch", action="store_true",
                        help="Also snapshot each epoch to <ckpt_dir>/epochs/"
                             "epoch_NNN.pt so a downstream sweep can pick the "
                             "checkpoint that minimises the true target metric "
                             "(e.g. fused verification EER) instead of a proxy")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Make Python random, NumPy, PyTorch (CPU + CUDA) deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.seed is not None:
        set_seed(args.seed)
        print(f"Seed: {args.seed}")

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
    elif dataset_name == "kmt_keystroke" or dataset_name == "kmt_mouse":
        from pathlib import Path as _Path
        ks, ms, _idx = load_kmt(
            _Path(cfg["data"]["kmt_root_dir"]),
            use_false_data=cfg["data"].get("kmt_use_false_data", False),
            min_keystrokes=cfg["data"].get("kmt_min_keystrokes", 16),
            min_mouse_events=cfg["data"].get("kmt_min_mouse_events", 16),
        )
        sessions_raw = ks if dataset_name == "kmt_keystroke" else ms
        sessions_raw = window_sessions(
            sessions_raw,
            window_size=cfg["data"]["sequence_length"],
            stride=cfg["data"]["kmt_window_stride"],
            pad_remainder=cfg["data"].get("kmt_pad_remainder", True),
        )
    elif dataset_name == "bbmas_keystroke" or dataset_name == "bbmas_mouse":
        from pathlib import Path as _Path
        ks, ms = load_bbmas(
            _Path(cfg["data"]["bbmas_root_dir"]),
            n_sessions_per_user=cfg["data"].get("bbmas_n_sessions", 10),
            min_events_per_session=cfg["data"].get("bbmas_min_events", 16),
            keystroke_vocab=cfg["data"].get("bbmas_keystroke_vocab", "bbmas"),
        )
        sessions_raw = ks if dataset_name == "bbmas_keystroke" else ms
        sessions_raw = window_sessions(
            sessions_raw,
            window_size=cfg["data"]["sequence_length"],
            stride=cfg["data"]["bbmas_window_stride"],
            pad_remainder=cfg["data"].get("bbmas_pad_remainder", True),
        )
    elif dataset_name in (
        "bbmas_tablet_keystroke",
        "bbmas_tablet_touch",
        "bbmas_tablet_accel",
        "bbmas_tablet_gyro",
    ):
        from pathlib import Path as _Path
        ks, tc, ac, gy = load_bbmas_tablet(
            _Path(cfg["data"]["bbmas_root_dir"]),
            n_sessions_per_user=cfg["data"].get("bbmas_n_sessions", 10),
            min_events_per_session=cfg["data"].get("bbmas_min_events", 16),
        )
        modality_map = {
            "bbmas_tablet_keystroke": ks,
            "bbmas_tablet_touch": tc,
            "bbmas_tablet_accel": ac,
            "bbmas_tablet_gyro": gy,
        }
        sessions_raw = modality_map[dataset_name]
        sessions_raw = window_sessions(
            sessions_raw,
            window_size=cfg["data"]["sequence_length"],
            stride=cfg["data"]["bbmas_window_stride"],
            pad_remainder=cfg["data"].get("bbmas_pad_remainder", True),
        )
    elif dataset_name in (
        "hmog_keystroke",
        "hmog_touch",
        "hmog_accel",
        "hmog_gyro",
    ):
        from pathlib import Path as _Path
        # HMOG uses the REAL 24 sessions per subject (not chopped pseudo-sessions).
        # bbmas_* config keys are reused for the shared window/split machinery.
        ks, tc, ac, gy = load_hmog(
            _Path(cfg["data"]["bbmas_root_dir"]),
            n_sessions_per_user=cfg["data"].get("bbmas_n_sessions", 24),
            min_events_per_session=cfg["data"].get("bbmas_min_events", 16),
            task_filter=cfg["data"].get("hmog_task_filter", "writing"),
            touch_source=cfg["data"].get("hmog_touch_source", "TouchEvent"),
            imu_decimate=cfg["data"].get("hmog_imu_decimate", 4),
            min_imu_events=cfg["data"].get("hmog_min_imu_events", 200),
        )
        modality_map = {
            "hmog_keystroke": ks,
            "hmog_touch": tc,
            "hmog_accel": ac,
            "hmog_gyro": gy,
        }
        sessions_raw = modality_map[dataset_name]
        sessions_raw = window_sessions(
            sessions_raw,
            window_size=cfg["data"]["sequence_length"],
            stride=cfg["data"]["bbmas_window_stride"],
            pad_remainder=cfg["data"].get("bbmas_pad_remainder", True),
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name!r}")
    min_samples = cfg["training"]["min_samples_per_user"]
    sessions_raw = {
        uid: s for uid, s in sessions_raw.items() if len(s) >= min_samples
    }
    print(f"Users after min_samples filter: {len(sessions_raw)}")

    train_raw, val_raw, test_raw, split_idx = split_sessions(
        sessions_raw,
        train_ratio=cfg["training"]["train_ratio"],
        val_ratio=cfg["training"]["val_ratio"],
        seed=cfg["training"]["split_seed"],
    )
    print(
        f"Split: train={len(train_raw)}  val={len(val_raw)}  test={len(test_raw)}"
    )

    splits_path = Path(cfg["training"]["splits_path"])
    save_split_index(split_idx, splits_path)
    print(f"Saved split index to {splits_path}")

    # Fit scaler on TRAIN ONLY, then apply to all three splits
    passthrough_cols = (
        (cfg["data"]["num_features"] - 1,)
        if cfg["data"].get("use_key_embedding", False)
        else ()
    )
    clip_pct = cfg["data"].get("scaler_clip_percentile")
    if clip_pct is not None:
        print(f"Scaler: ClipMinMax at percentile {clip_pct} (outlier-robust)")
    scaler = fit_scaler(
        train_raw, passthrough_columns=passthrough_cols, clip_percentile=clip_pct,
    )
    train_sessions = transform_sessions(train_raw, scaler, passthrough_columns=passthrough_cols)
    val_sessions = transform_sessions(val_raw, scaler, passthrough_columns=passthrough_cols)
    test_sessions = transform_sessions(test_raw, scaler, passthrough_columns=passthrough_cols)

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
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print(f"Mining: {cfg['training']['mining']}  margin={cfg['training']['triplet_margin']}")

    epochs = args.epochs if args.epochs is not None else cfg["training"]["epochs"]

    trainer = Trainer(
        model=model,
        sessions=train_sessions,
        sequence_length=cfg["data"]["sequence_length"],
        batch_size=cfg["training"]["batch_size"],
        learning_rate=cfg["training"]["learning_rate"],
        triplet_margin=cfg["training"]["triplet_margin"],
        device=device,
        weight_decay=cfg["training"]["weight_decay"],
        val_sessions=val_sessions,
        mining=cfg["training"]["mining"],
        scheduler_patience=cfg["training"]["scheduler_patience"],
        warmup_epochs=cfg["training"].get("warmup_epochs", 0),
        warmup_mining=cfg["training"].get("warmup_mining", "batch_all"),
        augment=cfg["training"].get("augment", False),
        jitter_std=cfg["training"].get("jitter_std", 0.02),
        feature_dropout_p=cfg["training"].get("feature_dropout_p", 0.0),
        time_stretch_std=cfg["training"].get("time_stretch_std", 0.0),
        temperature=cfg["training"].get("temperature", 0.07),
        balanced_batch=cfg["training"].get("balanced_batch", False),
        num_users_per_batch=cfg["training"].get("num_users_per_batch", 8),
        num_windows_per_user=cfg["training"].get("num_windows_per_user", 8),
        lr_warmup_epochs=cfg["training"].get("lr_warmup_epochs", 0),
        lr_schedule=cfg["training"].get("lr_schedule", "plateau"),
        total_epochs=epochs,
    )

    ckpt_dir = args.ckpt_dir
    if args.run_name:
        ckpt_dir = ckpt_dir / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_csv = args.log_csv if args.log_csv else Path(cfg["training"]["log_csv"])
    if args.run_name and not args.log_csv:
        log_csv = log_csv.with_name(f"{log_csv.stem}_{args.run_name}.csv")
    log_csv.parent.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    best_val_eer = float("inf")
    best_val_loss = float("inf")
    have_eer_history = False
    cumulative_elapsed = 0.0
    t0 = time.time()

    if args.resume is not None:
        print(f"Resuming from {args.resume}", flush=True)
        state = torch.load(args.resume, map_location=device, weights_only=False)
        trainer.model.load_state_dict(state["model_state_dict"])
        trainer.optimizer.load_state_dict(state["optimizer_state_dict"])
        trainer.scheduler.load_state_dict(state["scheduler_state_dict"])
        start_epoch = state["epoch"] + 1
        best_val_eer = state["best_val_eer"]
        best_val_loss = state["best_val_loss"]
        have_eer_history = state["have_eer_history"]
        cumulative_elapsed = state.get("cumulative_elapsed_sec", 0.0)
        print(
            f"Resumed at completed epoch {state['epoch']}; "
            f"best val EER so far {best_val_eer:.4f}%; "
            f"continuing from epoch {start_epoch}",
            flush=True,
        )

    if args.resume is None:
        with open(log_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "train_loss", "val_loss", "val_eer_percent",
                "val_roc_auc", "lr", "elapsed_sec",
            ])

    eer_every = cfg["training"]["eer_eval_every"]
    seq_len = cfg["data"]["sequence_length"]

    for epoch in range(start_epoch, epochs + 1):
        train_loss = trainer.train_one_epoch(epoch)
        val_loss = trainer.evaluate()
        lr = trainer.optimizer.param_groups[0]["lr"]

        val_eer = ""
        val_auc = ""
        run_eer = eer_every and (epoch % eer_every == 0 or epoch == epochs)
        if run_eer:
            metrics = evaluate_verification(
                model, val_sessions, seq_len, device,
            )
            val_eer = f"{metrics['eer_percent']:.4f}"
            val_auc = f"{metrics['roc_auc']:.4f}"
            have_eer_history = True

        elapsed = (time.time() - t0) + cumulative_elapsed
        with open(log_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                val_eer, val_auc, f"{lr:.6g}", f"{elapsed:.1f}",
            ])

        msg = (
            f"Epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} "
            f"| lr {lr:.5f}"
        )
        if val_eer:
            msg += f" | val EER {val_eer}%  AUC {val_auc}"
        print(msg)

        # Best-model selection.
        #
        # EER is a valid *selector* only when it is computed every epoch. With
        # sparse EER eval (eer_every != 1, e.g. 999 to run fast) a single late
        # EER reading would clobber a better loss-selected checkpoint, because
        # best_val_eer starts at +inf so the first sparse EER always "wins" --
        # which silently saved the LAST epoch instead of the BEST one and made
        # fast-mode retrains non-reproducible. So we select by EER only in the
        # dense case (eer_every == 1); otherwise we select by val loss and keep
        # EER purely for monitoring.
        select_by_eer = eer_every == 1
        improved = False
        if select_by_eer:
            if run_eer:
                cur_eer = float(val_eer)
                if cur_eer < best_val_eer:
                    best_val_eer = cur_eer
                    improved = True
        elif val_loss < best_val_loss:
            best_val_loss = val_loss
            improved = True

        if improved:
            trainer.save_checkpoint(ckpt_dir / "best_model.pt")
            print(f"  -> Saved best (eer={best_val_eer:.4f}% loss={val_loss:.4f})")

        # Optional per-epoch snapshot so a downstream sweep can select the
        # checkpoint that minimises the true target (fused EER), not a proxy.
        if args.save_every_epoch:
            epoch_dir = ckpt_dir / "epochs"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            trainer.save_checkpoint(epoch_dir / f"epoch_{epoch:03d}.pt")

        # Resume snapshot: written every epoch so we can survive hibernation /
        # power loss / preemption. Overwrites the previous snapshot.
        torch.save(
            {
                "model_state_dict": trainer.model.state_dict(),
                "optimizer_state_dict": trainer.optimizer.state_dict(),
                "scheduler_state_dict": trainer.scheduler.state_dict(),
                "epoch": epoch,
                "best_val_eer": best_val_eer,
                "best_val_loss": best_val_loss,
                "have_eer_history": have_eer_history,
                "cumulative_elapsed_sec": elapsed,
            },
            ckpt_dir / "resume_state.pt",
        )

    print(f"\nTraining complete. Best val EER: {best_val_eer:.4f}%")

    if not args.no_onnx:
        trainer.load_checkpoint(ckpt_dir / "best_model.pt")
        onnx_path = ckpt_dir / "transformer_biencoder.onnx"
        export_model(
            model,
            onnx_path,
            sequence_length=cfg["data"]["sequence_length"],
            num_features=cfg["data"]["num_features"],
        )
        print(f"ONNX model exported to {onnx_path}")


if __name__ == "__main__":
    main()
