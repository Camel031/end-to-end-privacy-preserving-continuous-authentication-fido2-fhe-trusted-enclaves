"""SU-AIS BB-MAS (Syracuse + Assured Information Security) loader.

Source: https://dx.doi.org/10.21227/rpaz-0h66
  Belman et al., "Insights from BB-MAS - A Large Dataset for Typing,
  Gait and Swipes of the Same Person on Desktop, Tablet and Phone",
  arXiv:1912.02736, IEEE DataPort 2019.

117 users participated; this loader uses only the DESKTOP modalities
(keyboard + mouse) because that is what our Aalto-pretrained keystroke
encoder and our Sapimouse-pretrained mouse encoder target. Each user
has ~48 min of continuous interaction comprising fixed-text
transcription (Steve Jobs speech) + free-text response prompts.

Key files per user N (under ``data/bbmas/BB-MAS_Dataset/{N}/``):
  - ``{N}_Desktop_Keyboard.csv``  EID, key, direction, time
        direction = 0 (press) or 1 (release)
        ~9 000 events per user on average
  - ``{N}_Mouse_Move.csv``        EID, rX, rY, pX, pY, time
  - ``{N}_Mouse_Button.csv``      EID, rX, rY, pX, pY, LR, state, time
  - ``{N}_Mouse_Wheel.csv``       EID, rX, rY, pX, pY, delta, time

Since each user has ONE long continuous session, we chop it into
``n_sessions`` equal-time pseudo-sessions so the enrollment-template
eval protocol (mean of K sessions = template) used elsewhere in the
codebase carries over without modification.

Output schema mirrors the other loaders in this project:
  - keystroke: ``(n_events, 5)`` float32 with columns
    ``[hold, inter_key, press_lat, release_lat, key_id]``
  - mouse:     ``(n_events, 7)`` float32 with columns
    ``[dt_ms, dx, dy, speed, sin_angle, cos_angle, button_state_id]``
"""
from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path

import numpy as np


# ---- keystroke vocab built from observed key names in user data --------------

# 145 distinct key names observed across the 116 BB-MAS users. We keep
# id 0 reserved for padding so the all-zero row never matches a real
# keystroke. The list below is sorted for determinism. If a future
# user emits an unknown key it falls back to id 0 (padding) which is
# safe but loses signal.
BBMAS_KEYS: list[str] = [
    '', '!', '"', '#', '$', '%', '&', "'", '(', ')', '*', '+', ',', '-', '.',
    '/', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';', '<', '>',
    '?', '@',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O',
    'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o',
    'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z',
    '[', '\\', ']', '^', '_', '`', '{', '|', '}', '~',
    'APPS', 'BACKSPACE', 'CAPSLOCK', 'DELETE', 'DOWN', 'END', 'ENTER',
    'ESCAPE', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9',
    'F10', 'F11', 'F12', 'HOME', 'INSERT', 'LALT', 'LCTRL', 'LEFT',
    'LSHIFT', 'LWIN', 'NUM*', 'NUM+', 'NUM-', 'NUM.', 'NUM/', 'NUM0',
    'NUM1', 'NUM2', 'NUM3', 'NUM4', 'NUM5', 'NUM6', 'NUM7', 'NUM8',
    'NUM9', 'NUMLOCK', 'PAGE_DOWN', 'PAGE_UP', 'RALT', 'RCTRL', 'RIGHT',
    'RSHIFT', 'SCROLLLOCK', 'SPACE', 'TAB', 'UP',
]
BBMAS_KEY_TO_ID: dict[str, int] = {k: i + 1 for i, k in enumerate(BBMAS_KEYS)}
BBMAS_KEY_VOCAB_SIZE = len(BBMAS_KEYS) + 1  # +1 for PAD slot


# Aalto-compatible key-id mapping for cross-dataset transfer.
# Aalto: key_id = ord(c) - 32 for printable ASCII (range 32..126 -> 0..94),
# vocab_size = 95. We extend with extra slots 95..127 for BB-MAS named
# keys that have no printable ASCII equivalent; this expands the
# embedding table to size 128, leaving the first 95 rows directly
# loadable from an Aalto checkpoint.
_AALTO_VOCAB_SIZE = 95
AALTO_COMPAT_VOCAB_SIZE = 128

# Slots 95..127 (33 entries) for BB-MAS special keys. The ordering
# below is deterministic so the model can rely on slot 95 always
# being BACKSPACE, etc.
_AALTO_COMPAT_SPECIALS: list[str] = [
    'BACKSPACE', 'TAB', 'ENTER', 'ESCAPE',
    'LSHIFT', 'RSHIFT', 'LCTRL', 'RCTRL', 'LALT', 'RALT', 'LWIN',
    'CAPSLOCK', 'DELETE', 'INSERT', 'HOME', 'END', 'PAGE_UP', 'PAGE_DOWN',
    'UP', 'DOWN', 'LEFT', 'RIGHT',
    'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10', 'F11',
    # F12 and beyond truncated to fit slot budget; rare in practice.
]
_AALTO_COMPAT_SPECIAL_TO_ID: dict[str, int] = {
    k: _AALTO_VOCAB_SIZE + i for i, k in enumerate(_AALTO_COMPAT_SPECIALS)
}


def aalto_compat_key_id(key: str) -> int:
    """Map a BB-MAS key name to an Aalto-compatible key ID.

    Single-character printable ASCII: ``ord(c) - 32`` (range 0-94).
        - 'SPACE' is internally an empty string in some logs but the
          actual recorded key for whitespace is the literal ' ' which
          maps to id 0 (Aalto's convention).
    Named special key (BACKSPACE etc.): a slot in [95, 127].
    Unknown or out-of-range: 0 (treated as PAD-like).
    """
    if len(key) == 1:
        code = ord(key)
        if 32 <= code <= 126:
            return code - 32
        return 0
    if key in _AALTO_COMPAT_SPECIAL_TO_ID:
        return _AALTO_COMPAT_SPECIAL_TO_ID[key]
    # Numpad digits/operators: collapse to the same slot as the
    # equivalent non-numpad key. Saves vocab slots and matches the
    # intuition that NUM5 and 5 are the same character.
    if key.startswith('NUM') and len(key) > 3:
        rest = key[3:]
        if len(rest) == 1:
            code = ord(rest)
            if 32 <= code <= 126:
                return code - 32
    return 0


# ---- mouse feature normalisation (identical constants to kmt_loader) ---------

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


# Button state vocabulary (size 8, with 0 reserved for padding).
# Sapimouse uses ids 1..7; we map BB-MAS events into the same range
# so the Sapimouse-pretrained mouse encoder's `key_embedding` lookup
# stays semantically aligned during transfer.
_BTN_MOVE = 1
_BTN_LEFT_PRESS = 2
_BTN_LEFT_RELEASE = 3
_BTN_RIGHT_PRESS = 4
_BTN_RIGHT_RELEASE = 5
_BTN_WHEEL_DOWN = 6
_BTN_WHEEL_UP = 7


def _parse_time(s: str) -> float:
    """Parse '2017-04-14 18:09:41.538' into epoch milliseconds."""
    try:
        dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f")
    except ValueError:
        # Some rows are missing milliseconds.
        dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    return dt.timestamp() * 1000.0


# ---- per-user CSV readers ----------------------------------------------------

def _read_keystrokes(path: Path) -> list[tuple[float, str, int]]:
    """Return ``(epoch_ms, key_name, direction)`` rows sorted by time."""
    rows: list[tuple[float, str, int]] = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for r in reader:
            if len(r) < 4:
                continue
            try:
                t = _parse_time(r[3])
                d = int(r[2])
            except (ValueError, IndexError):
                continue
            rows.append((t, r[1], d))
    rows.sort(key=lambda x: x[0])
    return rows


def _read_mouse_streams(
    move_path: Path, button_path: Path, wheel_path: Path,
) -> list[tuple[float, float, float, int]]:
    """Merge Move + Button + Wheel into one ``(epoch_ms, pX, pY, button_state)`` stream."""
    events: list[tuple[float, float, float, int]] = []

    if move_path.exists():
        with open(move_path, newline="") as f:
            reader = csv.reader(f); next(reader, None)
            for r in reader:
                if len(r) < 6:
                    continue
                try:
                    t = _parse_time(r[5])
                    px = float(r[3]); py = float(r[4])
                except (ValueError, IndexError):
                    continue
                events.append((t, px, py, _BTN_MOVE))

    if button_path.exists():
        with open(button_path, newline="") as f:
            reader = csv.reader(f); next(reader, None)
            for r in reader:
                if len(r) < 8:
                    continue
                try:
                    t = _parse_time(r[7])
                    px = float(r[3]); py = float(r[4])
                    lr = int(r[5])  # 0=left, 1=right
                    state = int(r[6])  # 0=pressed, 1=released
                except (ValueError, IndexError):
                    continue
                if lr == 0:
                    bs = _BTN_LEFT_PRESS if state == 0 else _BTN_LEFT_RELEASE
                else:
                    bs = _BTN_RIGHT_PRESS if state == 0 else _BTN_RIGHT_RELEASE
                events.append((t, px, py, bs))

    if wheel_path.exists():
        with open(wheel_path, newline="") as f:
            reader = csv.reader(f); next(reader, None)
            for r in reader:
                if len(r) < 7:
                    continue
                try:
                    t = _parse_time(r[6])
                    px = float(r[3]); py = float(r[4])
                    delta = float(r[5])
                except (ValueError, IndexError):
                    continue
                bs = _BTN_WHEEL_UP if delta > 0 else _BTN_WHEEL_DOWN
                events.append((t, px, py, bs))

    events.sort(key=lambda e: e[0])
    return events


# ---- feature extraction (Aalto/KMT-compatible schemas) -----------------------

# Timing caps -- BB-MAS event streams contain pathological values when
# modifier keys (LSHIFT, LCTRL, etc.) never get a clean release event:
# the next 'release' might fire seconds or minutes later, blowing up
# hold/inter latencies. Without clipping, the StandardScaler fits a
# huge std on these outliers and the real 0.1 s keystrokes z-score
# down to near-zero, killing the gradient signal.
_HOLD_CAP_S = 2.0
_INTER_CAP_S = 5.0
_PRESS_LAT_CAP_S = 5.0


def _extract_keystroke_features(
    events: list[tuple[float, str, int]],
    vocab: str = "bbmas",
) -> np.ndarray:
    """Pair press/release events and emit a (n, 5) array.

    ``vocab`` selects how the 5th column (key id) is encoded:
      - "bbmas": dataset-native vocab (148 slots, our default trainer).
      - "aalto_compat": ASCII-printable -> ord(c) - 32 (Aalto's scheme,
        95 slots) extended with 33 slots for BB-MAS named keys, total
        128 slots. Used to load Aalto pretrained weights.
    """
    pending: dict[str, list[float]] = {}
    pairs: list[tuple[float, float, str]] = []
    for t, key, direction in events:
        if direction == 0:  # press
            pending.setdefault(key, []).append(t)
        elif direction == 1:  # release
            if pending.get(key):
                press_t = pending[key].pop(0)
                pairs.append((press_t, t, key))
    pairs.sort(key=lambda p: p[0])
    if not pairs:
        return np.zeros((0, 5), dtype=np.float32)

    feats = np.zeros((len(pairs), 5), dtype=np.float32)
    prev_press: float | None = None
    prev_release: float | None = None
    for i, (press_t, release_t, key) in enumerate(pairs):
        hold = max(release_t - press_t, 0.0) / 1000.0  # to seconds for parity
        hold = min(hold, _HOLD_CAP_S)
        if prev_press is None:
            inter = 0.0
            press_lat = 0.0
            release_lat = 0.0
        else:
            inter = max(press_t - prev_release, 0.0) / 1000.0
            inter = min(inter, _INTER_CAP_S)
            press_lat = max(press_t - prev_press, 0.0) / 1000.0
            press_lat = min(press_lat, _PRESS_LAT_CAP_S)
            release_lat = hold + inter
        if vocab == "aalto_compat":
            key_id = float(aalto_compat_key_id(key))
        else:
            key_id = float(BBMAS_KEY_TO_ID.get(key, 0))
        feats[i] = (hold, inter, press_lat, release_lat, key_id)
        prev_press = press_t
        prev_release = release_t
    return feats


def _extract_mouse_features(events: list[tuple[float, float, float, int]]) -> np.ndarray:
    if not events:
        return np.zeros((0, 7), dtype=np.float32)
    rows = np.zeros((len(events), 7), dtype=np.float32)
    prev_t: float | None = None
    prev_x: float | None = None
    prev_y: float | None = None
    for i, (t, px, py, bs) in enumerate(events):
        if prev_t is None:
            dt = 0.0; dx = 0.0; dy = 0.0
        else:
            dt = max(t - prev_t, 0.0)
            dx = px - prev_x
            dy = py - prev_y
        if dt > 0.0 and (dx != 0.0 or dy != 0.0):
            ang = math.atan2(dy, dx)
            ang_sin = math.sin(ang); ang_cos = math.cos(ang)
        else:
            ang_sin = 0.0; ang_cos = 0.0
        rows[i] = (
            _norm_dt(dt), _norm_d(dx), _norm_d(dy),
            _norm_speed(dx, dy, dt),
            ang_sin, ang_cos, float(bs),
        )
        prev_t = t; prev_x = px; prev_y = py
    return rows


# ---- session chopping --------------------------------------------------------

def _chop_into_sessions(
    keystrokes: np.ndarray,
    keystroke_times: list[float],
    mouse: np.ndarray,
    mouse_times: list[float],
    n_sessions: int,
    min_events: int = 16,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split one user's stream into ``n_sessions`` equal-time pseudo-sessions.

    Returns a list of ``(ks_array, ms_array)`` pairs. Sessions that fail
    ``min_events`` on either modality are dropped.
    """
    times = [*keystroke_times, *mouse_times]
    if not times:
        return []
    t_start = min(times)
    t_end = max(times)
    if t_end <= t_start:
        return []
    dt = (t_end - t_start) / float(n_sessions)
    if dt <= 0:
        return []

    out: list[tuple[np.ndarray, np.ndarray]] = []
    for s in range(n_sessions):
        lo = t_start + s * dt
        hi = t_start + (s + 1) * dt
        ks_mask = np.asarray([(lo <= t < hi) for t in keystroke_times], dtype=bool)
        ms_mask = np.asarray([(lo <= t < hi) for t in mouse_times], dtype=bool)
        ks = keystrokes[ks_mask] if keystrokes.size else keystrokes
        ms = mouse[ms_mask] if mouse.size else mouse
        if len(ks) < min_events or len(ms) < min_events:
            continue
        out.append((ks, ms))
    return out


# ---- public loader -----------------------------------------------------------

def load_bbmas(
    root_dir: Path,
    n_sessions_per_user: int = 10,
    min_events_per_session: int = 16,
    keystroke_vocab: str = "bbmas",
) -> tuple[dict[str, list[np.ndarray]], dict[str, list[np.ndarray]]]:
    """Load BB-MAS desktop keystroke + mouse, chopped into pseudo-sessions.

    Args:
        root_dir: directory containing per-user folders named ``{N}/``.
        n_sessions_per_user: split each user's continuous stream into
            this many equal-time pseudo-sessions.
        min_events_per_session: drop sessions with fewer events on
            either modality.

    Returns:
        ``(keystroke_sessions, mouse_sessions)`` where each dict maps
        ``user_id -> list[np.ndarray]``. Same user keys, same session
        ordering, so element ``i`` of both dicts is the same pseudo-
        session (paired across modalities).
    """
    keystroke_sessions: dict[str, list[np.ndarray]] = {}
    mouse_sessions: dict[str, list[np.ndarray]] = {}
    user_dirs = sorted(
        (d for d in Path(root_dir).iterdir() if d.is_dir() and d.name.isdigit()),
        key=lambda p: int(p.name),
    )
    for d in user_dirs:
        uid = d.name
        kb_path = d / f"{uid}_Desktop_Keyboard.csv"
        if not kb_path.exists():
            continue
        ks_events = _read_keystrokes(kb_path)
        if not ks_events:
            continue
        mouse_events = _read_mouse_streams(
            d / f"{uid}_Mouse_Move.csv",
            d / f"{uid}_Mouse_Button.csv",
            d / f"{uid}_Mouse_Wheel.csv",
        )

        # Build pair lists in time order for chopping.
        # The keystroke press_t list aligns with the rows of the
        # feature array via _extract_keystroke_features (which sorts
        # by press_t).
        pending: dict[str, list[float]] = {}
        ks_press_times: list[float] = []
        for t, key, direction in ks_events:
            if direction == 0:
                pending.setdefault(key, []).append(t)
            elif direction == 1 and pending.get(key):
                ks_press_times.append(pending[key].pop(0))
        ks_press_times.sort()

        ks_arr = _extract_keystroke_features(ks_events, vocab=keystroke_vocab)
        ms_times = [e[0] for e in mouse_events]
        ms_arr = _extract_mouse_features(mouse_events)

        sessions = _chop_into_sessions(
            ks_arr, ks_press_times, ms_arr, ms_times,
            n_sessions=n_sessions_per_user,
            min_events=min_events_per_session,
        )
        if not sessions:
            continue
        keystroke_sessions[uid] = [s[0] for s in sessions]
        mouse_sessions[uid] = [s[1] for s in sessions]

    return keystroke_sessions, mouse_sessions
