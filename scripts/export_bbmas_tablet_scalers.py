"""Fit and persist MinMaxScalers for the BB-MAS tablet mobile path.

For each modality in (keystroke, accel):

  1. Read ``configs/bbmas_tablet_<modality>.yaml`` for the windowing and
     feature shape parameters.
  2. Load the BB-MAS tablet 4-modality dataset via
     ``src.data.bbmas_tablet_loader.load_bbmas_tablet`` and restrict to
     the train users listed in ``docs/eval/bbmas_tablet_splits.json``.
  3. Window the train split exactly the way the training pipeline does
     (``window_sessions`` with the per-modality sequence length, stride
     and ``pad_remainder``).
  4. Fit a ``MinMaxScaler`` with ``fit_scaler``, passing through the
     categorical key-id column for keystroke and no passthrough for
     accel.
  5. Save the joblib bundle to
     ``models/bbmas_tablet_<modality>_s0/scaler.pkl``.

Mirrors ``scripts/export_for_deploy.py`` but skips the ONNX export
because the mobile path keeps the .pt checkpoints (the Gramine-SGX
enclave only ships the PC ONNX).

Run with::

    python -m scripts.export_bbmas_tablet_scalers
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import yaml

from src.data.bbmas_tablet_loader import load_bbmas_tablet
from src.data.dataset_split import load_split_index
from src.data.feature_engineer import fit_scaler
from src.data.window_sampler import window_sessions


_MODALITIES = ("keystroke", "accel")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--ckpt-root", type=Path, default=Path("models"))
    parser.add_argument(
        "--splits-path",
        type=Path,
        default=Path("docs/eval/bbmas_tablet_splits.json"),
    )
    return parser.parse_args()


def _modality_sessions(
    all_modalities: tuple[
        dict[str, list],
        dict[str, list],
        dict[str, list],
        dict[str, list],
    ],
    modality: str,
) -> dict[str, list]:
    """Pick the right sessions dict out of the loader's 4-tuple."""
    ks, touch, accel, gyro = all_modalities
    if modality == "keystroke":
        return ks
    if modality == "accel":
        return accel
    raise ValueError(f"unsupported modality: {modality!r}")


def main() -> None:
    args = parse_args()

    cfgs: dict[str, dict] = {}
    for m in _MODALITIES:
        cfgs[m] = yaml.safe_load((args.config_dir / f"bbmas_tablet_{m}.yaml").read_text())

    # The loader returns all 4 modalities in one pass keyed on the same
    # user list so we only walk the on-disk data once.
    root_dir = Path(cfgs["keystroke"]["data"]["bbmas_root_dir"])
    n_sessions = cfgs["keystroke"]["data"].get("bbmas_n_sessions", 10)
    min_events = cfgs["keystroke"]["data"].get("bbmas_min_events", 16)
    print(f"Loading BB-MAS tablet data from {root_dir} ...")
    all_modalities = load_bbmas_tablet(
        root_dir,
        n_sessions_per_user=n_sessions,
        min_events_per_session=min_events,
    )
    ks_users = set(all_modalities[0].keys())
    accel_users = set(all_modalities[2].keys())
    print(f"  keystroke users: {len(ks_users)}  accel users: {len(accel_users)}")

    split_idx = load_split_index(args.splits_path)
    train_users = split_idx["train"]
    print(f"Loaded {len(train_users)} train users from {args.splits_path}")

    for m in _MODALITIES:
        cfg = cfgs[m]
        sessions = _modality_sessions(all_modalities, m)
        train_raw = {u: sessions[u] for u in train_users if u in sessions}
        if not train_raw:
            raise RuntimeError(
                f"no train sessions found for modality {m!r}; check the split file"
            )

        windowed = window_sessions(
            train_raw,
            window_size=cfg["data"]["sequence_length"],
            stride=cfg["data"]["bbmas_window_stride"],
            pad_remainder=cfg["data"].get("bbmas_pad_remainder", True),
        )
        windowed = {u: w for u, w in windowed.items() if w}
        print(
            f"[{m}] train users with windows: {len(windowed)}  "
            f"seq_len={cfg['data']['sequence_length']}  "
            f"stride={cfg['data']['bbmas_window_stride']}"
        )

        passthrough: tuple[int, ...] = (
            (cfg["data"]["num_features"] - 1,)
            if cfg["data"].get("use_key_embedding", False)
            else ()
        )
        scaler = fit_scaler(windowed, passthrough_columns=passthrough)

        out_dir = args.ckpt_root / f"bbmas_tablet_{m}_s0"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "scaler.pkl"
        joblib.dump(
            {
                "scaler": scaler,
                "passthrough_columns": passthrough,
                "num_features": cfg["data"]["num_features"],
                "sequence_length": cfg["data"]["sequence_length"],
                "stride": cfg["data"]["bbmas_window_stride"],
                "pad_remainder": cfg["data"].get("bbmas_pad_remainder", True),
            },
            out_path,
        )
        print(f"[{m}] wrote scaler bundle to {out_path}")


if __name__ == "__main__":
    main()
