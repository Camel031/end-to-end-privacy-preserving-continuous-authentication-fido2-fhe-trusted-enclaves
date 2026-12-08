"""Aalto Keystrokes dataset loader (Dhakal et al. CHI 2018).

Source: https://userinterfaces.aalto.fi/136Mkeystrokes/

Each participant TSV contains all keystrokes the user typed across many
test_sections (one sentence per section). We split per test_section and
extract the same five features the CMU pipeline uses:

    [hold_latency, inter_key_latency, press_latency, release_latency,
     ascii_normalized]

Times are in seconds (Aalto stores ms; we divide by 1000). ASCII is
normalized to [0, 1] over the printable range 32..126.

Glitched events (release < press, missing letter, non-printable letter)
are dropped silently — they are < 1% of the dataset and removing them
keeps the feature pipeline simple.
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import numpy as np

# Aalto SENTENCE / USER_INPUT fields can be longer than the default csv
# field size limit (131072 bytes) for users who pasted very long
# transcription sentences. Lift the limit so csv.DictReader does not
# choke on them mid-file.
csv.field_size_limit(sys.maxsize)

PRINTABLE_LO = 32
PRINTABLE_HI = 126
PRINTABLE_RANGE = PRINTABLE_HI - PRINTABLE_LO  # 94


def _is_printable_letter(letter: str) -> bool:
    """Aalto stores LETTER as the literal character or a key name like 'SHIFT'."""
    if not letter or len(letter) != 1:
        return False
    code = ord(letter)
    return PRINTABLE_LO <= code <= PRINTABLE_HI


def load_user_file(
    path: Path,
    key_id_passthrough: bool = False,
) -> list[np.ndarray]:
    """Parse one Aalto per-user TSV into a list of test_section feature arrays.

    Returns a list where each element has shape `(n_keystrokes, 5)`. Empty
    test_sections (no valid keystrokes) are dropped.

    If `key_id_passthrough` is True the 5th feature is the integer key
    id in `[0, PRINTABLE_RANGE]` (95 distinct keys) rather than the
    normalized [0,1] value. Downstream code must skip MinMaxScaler on
    this column and embed it via `nn.Embedding`.
    """
    sections: dict[int, list[tuple]] = {}  # test_section_id -> [(press_s, release_s, letter), ...]
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            try:
                press = float(row["PRESS_TIME"]) / 1000.0
                release = float(row["RELEASE_TIME"]) / 1000.0
            except (KeyError, TypeError, ValueError):
                continue
            if release <= press:
                continue
            letter = row.get("LETTER") or ""
            if not _is_printable_letter(letter):
                continue
            try:
                ts_id = int(row["TEST_SECTION_ID"])
            except (KeyError, TypeError, ValueError):
                continue
            sections.setdefault(ts_id, []).append((press, release, letter))

    out: list[np.ndarray] = []
    for ts_id, events in sections.items():
        events.sort(key=lambda e: e[0])  # sort by press time
        feats = np.zeros((len(events), 5), dtype=np.float32)
        prev_press = None
        prev_release = None
        for i, (press, release, letter) in enumerate(events):
            hold = release - press
            if prev_press is None:
                inter = 0.0
                press_lat = 0.0
                release_lat = 0.0
            else:
                inter = press - prev_release
                press_lat = press - prev_press
                release_lat = hold + inter
            if key_id_passthrough:
                key_val = float(ord(letter) - PRINTABLE_LO)
            else:
                key_val = (ord(letter) - PRINTABLE_LO) / PRINTABLE_RANGE
            feats[i] = (hold, inter, press_lat, release_lat, key_val)
            prev_press = press
            prev_release = release
        if len(feats) > 0:
            out.append(feats)
    return out


def load_aalto(
    files_dir: Path,
    max_users: int | None = None,
    min_sections_per_user: int = 1,
    seed: int = 0,
    key_id_passthrough: bool = False,
) -> dict[str, list[np.ndarray]]:
    """Load Aalto users from the extracted `files/` directory.

    Args:
        files_dir: directory containing `<participant_id>.txt` per user.
        max_users: if set, randomly subsample to this many users (after
            min_sections filter). Use `None` to load all.
        min_sections_per_user: drop users with fewer test_sections than this.
        seed: RNG seed for the subsample.

    Returns:
        `{participant_id_str: [test_section_array, ...]}`
    """
    rng = random.Random(seed)
    user_paths = sorted(files_dir.glob("*.txt"))
    rng.shuffle(user_paths)

    sessions: dict[str, list[np.ndarray]] = {}
    for path in user_paths:
        uid = path.stem
        sects = load_user_file(path, key_id_passthrough=key_id_passthrough)
        if len(sects) < min_sections_per_user:
            continue
        sessions[uid] = sects
        if max_users is not None and len(sessions) >= max_users:
            break
    return sessions
