from pathlib import Path
from typing import Any

import numpy as np
import requests

CMU_URL = "https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv"
CMU_FEATURE_NAMES = [
    "hold_latency",
    "inter_key_latency",
    "press_latency",
    "release_latency",
    "ascii_normalized",
]

# The password is ".tie5Roanl" — typed as 11 key events (Shift+r = 2 events).
# CSV column naming: H.period, H.t, ..., H.five, H.Shift.r, ..., H.Return
# We map each character to its CMU column key name.
_PASSWORD_KEYS = [
    (".", "period"),
    ("t", "t"),
    ("i", "i"),
    ("e", "e"),
    ("5", "five"),
    ("R", "Shift.r"),
    ("o", "o"),
    ("a", "a"),
    ("n", "n"),
    ("l", "l"),
    ("\n", "Return"),
]


def download_cmu_dataset(
    cache_dir: Path | str = "data/cmu_keystroke",
    url: str = CMU_URL,
) -> Path:
    """Download CMU Keystroke dataset CSV if not already cached."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / "DSL-StrongPasswordData.csv"

    if csv_path.exists():
        return csv_path

    response = requests.get(url, timeout=60)
    response.raise_for_status()
    csv_path.write_bytes(response.content)
    return csv_path


def parse_cmu_sessions(csv_path: Path) -> dict[str, list[np.ndarray]]:
    """Parse CMU CSV into per-subject session feature arrays.

    Returns:
        dict mapping subject_id -> list of numpy arrays,
        each array has shape (num_keystrokes, 5).
    """
    import csv

    sessions: dict[str, list[np.ndarray]] = {}

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            subject = row["subject"]
            features = _extract_features_from_row(row)
            if subject not in sessions:
                sessions[subject] = []
            sessions[subject].append(features)

    return sessions


def _extract_features_from_row(row: dict[str, Any]) -> np.ndarray:
    """Extract 5-feature keystroke vector from a single CSV row.

    Features per keystroke:
        0: hold_latency (H.key)
        1: inter_key_latency (UD.prev.key) — 0 for first key
        2: press_latency (DD.prev.key) — 0 for first key
        3: release_latency (computed: hold + inter_key)
        4: ascii_normalized (char ASCII / 127)
    """
    features = []

    for i, (char, key_name) in enumerate(_PASSWORD_KEYS):
        hold = float(row[f"H.{key_name}"])

        if i == 0:
            inter_key = 0.0
            press_lat = 0.0
        else:
            prev_key = _PASSWORD_KEYS[i - 1][1]
            dd_col = f"DD.{prev_key}.{key_name}"
            ud_col = f"UD.{prev_key}.{key_name}"
            inter_key = float(row[ud_col])
            press_lat = float(row[dd_col])

        release_lat = hold + inter_key
        ascii_norm = ord(char) / 127.0

        features.append([hold, inter_key, press_lat, release_lat, ascii_norm])

    return np.array(features, dtype=np.float32)
