"""Edge Hill KMT (Keyboard + Mouse + Touchscreen) dataset loader.

Source: https://data.mendeley.com/datasets/fnf8b85kr6/1
  Nnamoko et al., "A behaviour biometrics dataset for user
  identification and authentication", Data in Brief 2022.

88 users, each performed 10 legitimate card-form data entries
(true_data) and 10 illegitimate ones (false_data, drawn from other
users entering the same card details). Per session, both keyboard
events and mouse events are recorded with timestamps from the same
clock -- so the keystroke and mouse arrays for a single
(user, true_session) are paired sample of the same person doing the
same activity at the same time.

This is exactly the input needed to compute a true joint EER for a
multimodal continuous-authentication system, which the Aalto +
Sapimouse Monte-Carlo simulation could only estimate under an
independence assumption.

This loader emits two parallel session dicts, one per modality, both
keyed by ``user_id`` -> ``list[(seq_len, num_features) np.ndarray]``.
A single session in the keystroke dict at index ``i`` corresponds to
the same session in the mouse dict at index ``i`` -- caller can use
both for paired-pair EER computation.

Keystroke features (5 dims, identical schema to Aalto loader):
    [hold, inter_key, press_lat, release_lat, key_id]
    key_id is a 1-indexed integer into the KMT_KEY_VOCAB (size 77+1).

Mouse features (7 dims, identical schema to mouse_loader):
    [dt_ms, dx, dy, speed, sin(angle), cos(angle), button_state_id]
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np


# ---- keystroke key vocabulary ------------------------------------------------

# 77 unique key names appear across all 88 users' true_data. Reserve id 0
# for padding so the all-zero row never matches a real keystroke.
KMT_KEYS: list[str] = [
    '#', "'", ',', '-', '.', '/', '0', '1', '2', '3', '4', '5', '6', '7',
    '8', '9', '=', '[', '\\', '`',
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l',
    'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z',
    'backspace', 'capslock', 'delete', 'down', 'enter', 'lctrl', 'left',
    'numlock', 'numpad0', 'numpad1', 'numpad2', 'numpad3', 'numpad4',
    'numpad5', 'numpad6', 'numpad7', 'numpad8', 'numpad9',
    'numpadadd', 'numpaddecimal', 'numpaddivide', 'numpadenter',
    'numpadsubstract', 'pagedown', 'rctrl', 'right', 'rshift', 'shift',
    'spacebar', 'tab', 'up',
]
KMT_KEY_TO_ID: dict[str, int] = {k: i + 1 for i, k in enumerate(KMT_KEYS)}
KMT_KEY_VOCAB_SIZE = len(KMT_KEYS) + 1  # +1 for PAD slot

assert KMT_KEY_VOCAB_SIZE == 78


# ---- mouse feature normalisation (same constants as mouse_loader) ------------

_LOG_DT_DENOM = math.log1p(1000.0)
_LOG_D_DENOM = math.log1p(2000.0)
_LOG_SPEED_DENOM = math.log1p(10.0)


def _norm_dt(dt_ms: float) -> float:
    if dt_ms <= 0.0:
        return 0.0
    return math.log1p(dt_ms) / _LOG_DT_DENOM


def _norm_d(d: float) -> float:
    if d == 0.0:
        return 0.0
    s = 1.0 if d > 0.0 else -1.0
    return s * (math.log1p(abs(d)) / _LOG_D_DENOM)


def _norm_speed(dx: float, dy: float, dt_ms: float) -> float:
    if dt_ms <= 0.0:
        return 0.0
    v = math.sqrt(dx * dx + dy * dy) / dt_ms
    return min(1.5, math.log1p(v) / _LOG_SPEED_DENOM)


def _mouse_button_state(event: str) -> int:
    # KMT mouse Event values: 'movement', 'pressed', 'released', 'scroll'.
    # Map to the same 1..7 vocab the mouse_loader uses.
    mapping = {
        'movement': 1,        # NoButton-Move
        'pressed': 3,         # Left-Pressed (KMT doesn't say which button)
        'released': 4,        # Left-Released
        'scroll': 7,          # Other/Unknown
    }
    return mapping.get(event, 7)


# ---- per-session feature extractors -----------------------------------------

def _extract_keystroke_features(
    key_events: list[dict],
    key_id_passthrough: bool = True,
) -> np.ndarray:
    """Convert KMT key_events list into a (n, 5) feature array.

    Only paired (pressed, released) events for the same key are used. The
    paired event is identified by the next 'released' for the same key
    after a 'pressed', mirroring how pynput-style keyloggers emit.
    """
    presses: dict[str, list[float]] = {}
    pairs: list[tuple[float, float, str]] = []  # (press_epoch, release_epoch, key)
    for ev in key_events:
        key = ev.get('Key', '')
        epoch = float(ev.get('Epoch', 0.0))
        if ev.get('Event') == 'pressed':
            presses.setdefault(key, []).append(epoch)
        elif ev.get('Event') == 'released':
            if presses.get(key):
                press_epoch = presses[key].pop(0)
                pairs.append((press_epoch, epoch, key))

    pairs.sort(key=lambda p: p[0])
    if not pairs:
        return np.zeros((0, 5), dtype=np.float32)

    feats = np.zeros((len(pairs), 5), dtype=np.float32)
    prev_press: float | None = None
    prev_release: float | None = None
    for i, (press, release, key) in enumerate(pairs):
        hold = max(release - press, 0.0)
        if prev_press is None:
            inter = 0.0
            press_lat = 0.0
            release_lat = 0.0
        else:
            inter = max(press - prev_release, 0.0)
            press_lat = max(press - prev_press, 0.0)
            release_lat = hold + inter
        key_id = float(KMT_KEY_TO_ID.get(key, 0))
        if not key_id_passthrough:
            key_id = key_id / KMT_KEY_VOCAB_SIZE
        feats[i] = (hold, inter, press_lat, release_lat, key_id)
        prev_press = press
        prev_release = release
    return feats


def _extract_mouse_features(mouse_events: list[dict]) -> np.ndarray:
    """Convert KMT mouse_events list into a (n, 7) feature array."""
    if not mouse_events:
        return np.zeros((0, 7), dtype=np.float32)

    rows: list[np.ndarray] = []
    prev_t: float | None = None
    prev_x: float | None = None
    prev_y: float | None = None
    for ev in mouse_events:
        epoch = float(ev.get('Epoch', 0.0)) * 1000.0  # to ms for parity
        coords = ev.get('Coordinates', [0.0, 0.0])
        try:
            x = float(coords[0])
            y = float(coords[1])
        except (TypeError, ValueError, IndexError):
            continue
        bs_id = _mouse_button_state(ev.get('Event', ''))

        if prev_t is None:
            dt = 0.0
            dx = 0.0
            dy = 0.0
        else:
            dt = max(epoch - prev_t, 0.0)
            dx = x - prev_x
            dy = y - prev_y

        if dt > 0.0 and (dx != 0.0 or dy != 0.0):
            ang = math.atan2(dy, dx)
            ang_sin = math.sin(ang)
            ang_cos = math.cos(ang)
        else:
            ang_sin = 0.0
            ang_cos = 0.0
        rows.append(
            np.array(
                (
                    _norm_dt(dt),
                    _norm_d(dx),
                    _norm_d(dy),
                    _norm_speed(dx, dy, dt),
                    ang_sin,
                    ang_cos,
                    float(bs_id),
                ),
                dtype=np.float32,
            )
        )
        prev_t = epoch
        prev_x = x
        prev_y = y
    return np.stack(rows, axis=0) if rows else np.zeros((0, 7), dtype=np.float32)


# ---- public loader ----------------------------------------------------------

def load_kmt(
    root_dir: Path,
    use_false_data: bool = False,
    min_keystrokes: int = 16,
    min_mouse_events: int = 16,
) -> tuple[dict[str, list[np.ndarray]], dict[str, list[np.ndarray]], list[tuple[str, int]]]:
    """Load the Edge Hill KMT dataset (true_data only or true+false flat).

    For ``use_false_data=False`` the returned lists contain only
    legitimate sessions (user N typing card N). This is what the
    training pipeline uses to build a behaviour-only EER baseline.

    For proper biometric evaluation against the *same card content*
    (no content leakage), use ``load_kmt_split`` below which returns
    true_data and false_data as separate keyed dicts.
    """
    files = sorted(Path(root_dir).glob('raw_kmt_user_*.json'))
    keystroke_sessions: dict[str, list[np.ndarray]] = {}
    mouse_sessions: dict[str, list[np.ndarray]] = {}
    session_index: list[tuple[str, int]] = []

    for f in files:
        uid = f.stem.replace('raw_kmt_', '')  # 'user_0001'
        d = json.load(open(f))
        chunks = [('true', d.get('true_data', {}))]
        if use_false_data:
            chunks.append(('false', d.get('false_data', {})))
        ks_list: list[np.ndarray] = []
        ms_list: list[np.ndarray] = []
        local_idx = 0
        for tag, sessions in chunks:
            for sess_name in sorted(sessions.keys()):
                sess = sessions[sess_name]
                ks = _extract_keystroke_features(sess.get('key_events', []))
                ms = _extract_mouse_features(sess.get('mouse_events', []))
                if len(ks) < min_keystrokes or len(ms) < min_mouse_events:
                    continue
                ks_list.append(ks)
                ms_list.append(ms)
                session_index.append((uid, local_idx))
                local_idx += 1
        if ks_list and ms_list:
            keystroke_sessions[uid] = ks_list
            mouse_sessions[uid] = ms_list

    return keystroke_sessions, mouse_sessions, session_index


def load_kmt_split(
    root_dir: Path,
    min_keystrokes: int = 16,
    min_mouse_events: int = 16,
) -> tuple[dict, dict, dict, dict]:
    """Return (true_ks, true_ms, false_ks, false_ms) as per-user dicts.

    Each dict maps ``user_id -> list[np.ndarray]``. The 4 dicts share
    user keys and (for true_*) per-session pairing: true_ks[u][i] and
    true_ms[u][i] are the keystroke and mouse arrays for one session
    of user u entering their own card. false_ks[u][i] / false_ms[u][i]
    are the i-th session of some OTHER user entering user u's card
    (so the typed content is identical to true_*[u], only the typer
    differs -- the gold-standard impostor for content-blind biometric
    EER).
    """
    files = sorted(Path(root_dir).glob('raw_kmt_user_*.json'))
    true_ks: dict[str, list[np.ndarray]] = {}
    true_ms: dict[str, list[np.ndarray]] = {}
    false_ks: dict[str, list[np.ndarray]] = {}
    false_ms: dict[str, list[np.ndarray]] = {}

    for f in files:
        uid = f.stem.replace('raw_kmt_', '')
        d = json.load(open(f))

        for tag, store_ks, store_ms in (
            ('true_data', true_ks, true_ms),
            ('false_data', false_ks, false_ms),
        ):
            sessions = d.get(tag, {})
            ks_list: list[np.ndarray] = []
            ms_list: list[np.ndarray] = []
            for sess_name in sorted(sessions.keys()):
                sess = sessions[sess_name]
                ks = _extract_keystroke_features(sess.get('key_events', []))
                ms = _extract_mouse_features(sess.get('mouse_events', []))
                if len(ks) < min_keystrokes or len(ms) < min_mouse_events:
                    continue
                ks_list.append(ks)
                ms_list.append(ms)
            if ks_list and ms_list:
                store_ks[uid] = ks_list
                store_ms[uid] = ms_list

    return true_ks, true_ms, false_ks, false_ms
