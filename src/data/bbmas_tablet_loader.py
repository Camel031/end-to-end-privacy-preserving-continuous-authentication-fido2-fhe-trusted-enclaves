"""SU-AIS BB-MAS tablet (Nexus 9) loader.

Source: https://dx.doi.org/10.21227/rpaz-0h66
  Belman et al., "Insights from BB-MAS - A Large Dataset for Typing,
  Gait and Swipes of the Same Person on Desktop, Tablet and Phone",
  arXiv:1912.02736, IEEE DataPort 2019.

This loader targets the FR-1 Mobile platform: a Nexus 9 Android tablet
recording four synchronous modalities while the user completes the same
free-text + transcription tasks they did on the desktop. 117 users have
tablet data. Each user has ONE long continuous tablet session; we chop
it into ``n_sessions`` equal-time pseudo-sessions (the same recipe used
by ``bbmas_loader``) so the enrollment-template eval protocol used
elsewhere in the codebase carries over without modification.

Per-user files (all under ``data/bbmas/BB-MAS_Dataset/{N}/``):

  - ``{N}_HandTablet_Keyboard_(Nexus9).csv``
        Header: ``EID,key,direction,time``
        ``direction`` = 0 (press) or 1 (release).
        ``time`` format: ``YYYY-MM-DD HH:MM:SS.fff`` (dot-separated ms).
        89 distinct key names observed across all 117 users including
        named keys like ``SPACE``, ``BACKSPACE``, ``OTHER`` and the
        emoji ``U+1F602``.

  - ``{N}_HandTablet_TouchEvent_(Nexus9).csv``
        Header: ``EID,Xvalue,Yvalue,pressure,touchMajor,touchMinor,
                  pointerID,fingerOrientation,actionType,time``
        ``time`` format: ``Y-M-D H:M:S:ms`` (colon-separated ms, no
        zero-padding on month/day/hour).
        ``actionType`` mirrors Android ``MotionEvent.getAction()``:
            0   ACTION_DOWN
            1   ACTION_UP
            2   ACTION_MOVE
            5   ACTION_POINTER_DOWN (index 0)
            6   ACTION_POINTER_UP (index 0)
            261 ACTION_POINTER_DOWN with pointer index 1 = (1 << 8) | 5
            262 ACTION_POINTER_UP with pointer index 1   = (1 << 8) | 6
            517 ACTION_POINTER_DOWN with pointer index 2 = (2 << 8) | 5
        Rows with empty ``actionType`` always have ``time == 'null'``
        (intermediate frames from the raw Android logger); we drop
        these. ``pressure``, ``touchMajor`` and ``touchMinor`` are in
        device-specific units; we normalise both to ``[0, 1]`` by
        dividing by sensible upper bounds (see ``_PRESSURE_DENOM`` /
        ``_TOUCH_AREA_DENOM`` below).

  - ``{N}_HandTablet_Accelerometer_(Nexus9).csv``
        Header: ``EID,Xvalue,Yvalue,Zvalue,time``
        ``time`` format: ``YYYY-MM-DD HH:MM:SS.fff``.
        Roughly 100 Hz; values are in m/s^2 (gravity-included).

  - ``{N}_HandTablet_Gyroscope_(Nexus9).csv``
        Header: identical to Accelerometer.
        Roughly 100 Hz; values are in rad/s.

Output schema:
  - keystroke (n, 5): ``[hold, inter, press_lat, release_lat, key_id]``
        Same convention as ``bbmas_loader``. Timing in seconds, clipped
        with the same ``HOLD_CAP_S=2`` / ``INTER_CAP_S=5`` constants.
  - touch     (n, 6): ``[dt_norm, dx_norm, dy_norm, pressure_norm,
                          area_norm, touch_state_id]``
        ``dt_norm`` and ``dx_norm`` / ``dy_norm`` use the same log-scale
        normalisation as the desktop mouse loader. ``pressure_norm`` is
        clipped pressure / 1.0 (Android pressure is already in [0, 1]
        on Nexus 9; we still clip defensively). ``area_norm`` is
        ``touchMajor / 300`` (the 99th percentile across all users is
        ~200 device units; 300 leaves headroom while keeping signal in
        [0, 1]). ``touch_state_id`` is 1=down, 2=move, 3=up.
  - accel     (n, 4): ``[dt_norm, ax, ay, az]``
  - gyro      (n, 4): ``[dt_norm, gx, gy, gz]``
        Accel/gyro raw axes are kept as-is; the global ``StandardScaler``
        in the training pipeline will fit z-score normalisation over
        the train split.

All four modalities are chopped on the SAME equal-time grid (using
the union timeline of every modality), so element ``i`` of each output
dict is a paired pseudo-session across modalities.
"""
from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from src.data.bbmas_loader import (
    _HOLD_CAP_S,
    _INTER_CAP_S,
    _PRESS_LAT_CAP_S,
)


# ---- keystroke vocab built from the 117 tablet users -------------------------

# 89 distinct key names observed across all 117 BB-MAS tablet users
# (see scripts that built this list in the loader development log).
# id 0 is reserved for padding so an all-zero row never matches a real
# keystroke. The list is sorted so the mapping is deterministic across
# Python versions and platforms. Unknown keys (e.g. a future emoji we
# have not seen in BB-MAS) fall back to id 0, which is safe but loses
# signal.
TABLET_KEYS: list[str] = [
    '\n', '!', '"', '#', '$', '%', '&', "'", '(', ')', '*', '+', ',', '-', '.',
    '/', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';', '=', '?',
    '@',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O',
    'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'Y', 'Z',
    '\\', '_', '`',
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o',
    'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z',
    'BACKSPACE', 'OTHER', 'SPACE', '\U0001F602',
]
TABLET_KEY_TO_ID: dict[str, int] = {k: i + 1 for i, k in enumerate(TABLET_KEYS)}
TABLET_KEY_VOCAB_SIZE = len(TABLET_KEYS) + 1  # +1 for PAD slot (id 0)


# ---- touch / mouse-like feature normalisation --------------------------------

_LOG_DT_DENOM = math.log1p(1000.0)
_LOG_D_DENOM = math.log1p(2000.0)

# Nexus 9 screen resolution is 2048 x 1536 px, so |dx|, |dy| max out
# around 2048; ``_LOG_D_DENOM`` (built from 2000.0) keeps the log-norm
# in roughly [-1, 1].
# Nexus 9 touch pressure spans ~0.1 to ~1.6 (Android reports a
# device-specific scale that may exceed the "nominal" 0..1 range).
# 95th percentile across all 117 users is around 1.2; 1.6 leaves a
# small headroom while keeping the distribution centred near 0.5
# after division. Empirically choosing 1.0 collapses ~5 % of events
# to the clipped ceiling and washes out the high-pressure signal.
_PRESSURE_DENOM = 1.6
# ``touchMajor`` is in pixels. Observed 95th percentile is ~180 device
# units; 300 leaves headroom while keeping most values inside [0, 1].
_TOUCH_AREA_DENOM = 300.0


def _norm_dt(dt_ms: float) -> float:
    if dt_ms <= 0.0:
        return 0.0
    return math.log1p(dt_ms) / _LOG_DT_DENOM


def _norm_d(d: float) -> float:
    if d == 0.0:
        return 0.0
    s = 1.0 if d > 0.0 else -1.0
    return s * (math.log1p(abs(d)) / _LOG_D_DENOM)


# Touch state vocabulary (size 4, with 0 reserved for padding).
_TOUCH_DOWN = 1
_TOUCH_MOVE = 2
_TOUCH_UP = 3
TOUCH_STATE_VOCAB_SIZE = 4


def _touch_state_for(action_type: int) -> int | None:
    """Map Android MotionEvent.getAction() to a 3-state vocab.

    Down-like actions (single-touch DOWN, POINTER_DOWN for any pointer
    index) -> 1; Move -> 2; Up-like actions -> 3. Returns ``None`` for
    unknown values so callers can skip the row.
    """
    masked = action_type & 0xFF
    if masked == 0 or masked == 5:
        return _TOUCH_DOWN
    if masked == 2:
        return _TOUCH_MOVE
    if masked == 1 or masked == 6:
        return _TOUCH_UP
    return None


# ---- time parsing ------------------------------------------------------------

def _parse_time_dot(s: str) -> float:
    """Parse '2017-04-14 19:45:48.516' into epoch milliseconds."""
    try:
        dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f")
    except ValueError:
        dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    return dt.timestamp() * 1000.0


def _parse_time_colon(s: str) -> float | None:
    """Parse '2017-4-14 19:45:50:730' (touch event format) to epoch ms.

    Month, day and hour may be missing zero-padding. Milliseconds are
    delimited by a colon, not a dot. Returns ``None`` for the literal
    ``'null'`` placeholder used by intermediate touch frames.
    """
    if s == 'null' or not s:
        return None
    # Rsplit on ':' to peel off the milliseconds; whatever remains is
    # the date + 'HH:MM:SS' which strptime handles fine.
    head, sep, ms_part = s.rpartition(':')
    if not sep:
        return None
    try:
        dt = datetime.strptime(head, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    try:
        ms = int(ms_part)
    except ValueError:
        ms = 0
    return dt.timestamp() * 1000.0 + float(ms)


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
                t = _parse_time_dot(r[3])
                d = int(r[2])
            except (ValueError, IndexError):
                continue
            rows.append((t, r[1], d))
    rows.sort(key=lambda x: x[0])
    return rows


def _read_touch(path: Path) -> list[tuple[float, float, float, float, float, int]]:
    """Return ``(epoch_ms, x, y, pressure, area, state)`` rows sorted by time."""
    rows: list[tuple[float, float, float, float, float, int]] = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for r in reader:
            if len(r) < 10:
                continue
            at_raw = r[8]
            t_raw = r[9]
            if not at_raw:
                # Intermediate frame; always has time == 'null'. Skip.
                continue
            t = _parse_time_colon(t_raw)
            if t is None:
                continue
            try:
                action_type = int(float(at_raw))
            except ValueError:
                continue
            state = _touch_state_for(action_type)
            if state is None:
                continue
            try:
                x = float(r[1])
                y = float(r[2])
                pressure = float(r[3])
                area = float(r[4])
            except ValueError:
                continue
            rows.append((t, x, y, pressure, area, state))
    rows.sort(key=lambda e: e[0])
    return rows


def _read_imu(path: Path) -> list[tuple[float, float, float, float]]:
    """Return ``(epoch_ms, x, y, z)`` rows sorted by time."""
    rows: list[tuple[float, float, float, float]] = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for r in reader:
            if len(r) < 5:
                continue
            try:
                t = _parse_time_dot(r[4])
                x = float(r[1])
                y = float(r[2])
                z = float(r[3])
            except (ValueError, IndexError):
                continue
            rows.append((t, x, y, z))
    rows.sort(key=lambda e: e[0])
    return rows


# ---- feature extraction ------------------------------------------------------

def _extract_keystroke_features(
    events: list[tuple[float, str, int]],
) -> tuple[np.ndarray, list[float]]:
    """Pair press/release events and emit a ``(n, 5)`` array.

    Also returns the list of press times aligned with the rows of the
    feature array so the session chopper can mask events by time.
    """
    pending: dict[str, list[float]] = {}
    pairs: list[tuple[float, float, str]] = []
    for t, key, direction in events:
        if direction == 0:
            pending.setdefault(key, []).append(t)
        elif direction == 1 and pending.get(key):
            press_t = pending[key].pop(0)
            pairs.append((press_t, t, key))
    pairs.sort(key=lambda p: p[0])
    if not pairs:
        return np.zeros((0, 5), dtype=np.float32), []

    feats = np.zeros((len(pairs), 5), dtype=np.float32)
    press_times: list[float] = []
    prev_press: float | None = None
    prev_release: float | None = None
    for i, (press_t, release_t, key) in enumerate(pairs):
        hold = max(release_t - press_t, 0.0) / 1000.0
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
        key_id = float(TABLET_KEY_TO_ID.get(key, 0))
        feats[i] = (hold, inter, press_lat, release_lat, key_id)
        press_times.append(press_t)
        prev_press = press_t
        prev_release = release_t
    return feats, press_times


def _extract_touch_features(
    events: list[tuple[float, float, float, float, float, int]],
) -> np.ndarray:
    if not events:
        return np.zeros((0, 6), dtype=np.float32)
    rows = np.zeros((len(events), 6), dtype=np.float32)
    prev_t: float | None = None
    prev_x: float | None = None
    prev_y: float | None = None
    for i, (t, x, y, pressure, area, state) in enumerate(events):
        if prev_t is None:
            dt = 0.0
            dx = 0.0
            dy = 0.0
        else:
            dt = max(t - prev_t, 0.0)
            dx = x - prev_x
            dy = y - prev_y
        p_n = max(0.0, min(1.0, pressure / _PRESSURE_DENOM))
        a_n = max(0.0, min(1.0, area / _TOUCH_AREA_DENOM))
        rows[i] = (
            _norm_dt(dt), _norm_d(dx), _norm_d(dy),
            p_n, a_n, float(state),
        )
        prev_t = t
        prev_x = x
        prev_y = y
    return rows


def _extract_imu_features(
    events: list[tuple[float, float, float, float]],
) -> np.ndarray:
    if not events:
        return np.zeros((0, 4), dtype=np.float32)
    rows = np.zeros((len(events), 4), dtype=np.float32)
    prev_t: float | None = None
    for i, (t, x, y, z) in enumerate(events):
        if prev_t is None:
            dt = 0.0
        else:
            dt = max(t - prev_t, 0.0)
        rows[i] = (_norm_dt(dt), x, y, z)
        prev_t = t
    return rows


# ---- paired pseudo-session chopping -----------------------------------------

def _chop_paired(
    arrays_and_times: list[tuple[np.ndarray, list[float]]],
    n_sessions: int,
    min_events: int,
) -> list[list[np.ndarray]]:
    """Split a per-user multi-modal stream into ``n_sessions`` paired chunks.

    ``arrays_and_times`` is a list of ``(feature_array, event_times)``
    pairs, one per modality. All modalities must have the same event
    times list length as their feature array's first axis.

    Returns a list with ``n_sessions`` (or fewer, after dropping) items,
    each being a list ``[ks, touch, accel, gyro]`` of feature arrays
    aligned in time. A session is dropped if ANY modality has fewer
    than ``min_events`` events in that chunk.
    """
    # Compute union timeline so all four modalities share the same grid.
    all_times: list[float] = []
    for _, ts in arrays_and_times:
        all_times.extend(ts)
    if not all_times:
        return []
    t_start = min(all_times)
    t_end = max(all_times)
    if t_end <= t_start:
        return []
    dt = (t_end - t_start) / float(n_sessions)
    if dt <= 0:
        return []

    out: list[list[np.ndarray]] = []
    for s in range(n_sessions):
        lo = t_start + s * dt
        hi = t_start + (s + 1) * dt
        chunk: list[np.ndarray] = []
        keep = True
        for arr, ts in arrays_and_times:
            if not ts:
                keep = False
                break
            ts_a = np.asarray(ts, dtype=np.float64)
            mask = (ts_a >= lo) & (ts_a < hi)
            sub = arr[mask] if arr.size else arr
            if len(sub) < min_events:
                keep = False
                break
            chunk.append(sub)
        if keep:
            out.append(chunk)
    return out


# ---- public loader -----------------------------------------------------------

def load_bbmas_tablet(
    root_dir: Path,
    n_sessions_per_user: int = 10,
    min_events_per_session: int = 16,
) -> tuple[
    dict[str, list[np.ndarray]],
    dict[str, list[np.ndarray]],
    dict[str, list[np.ndarray]],
    dict[str, list[np.ndarray]],
]:
    """Load BB-MAS tablet 4-modality data, chopped into paired pseudo-sessions.

    Args:
        root_dir: directory containing per-user folders named ``{N}/``.
        n_sessions_per_user: split each user's continuous stream into
            this many equal-time pseudo-sessions on the union timeline.
        min_events_per_session: drop a session if ANY of the four
            modalities has fewer than this many events in the chunk.

    Returns:
        Four dicts ``(keystroke, touch, accel, gyro)``, each mapping
        ``user_id -> list[np.ndarray]``. Same user keys and same session
        ordering across all four dicts, so element ``i`` of all four
        dicts is the same pseudo-session paired across modalities.
    """
    keystroke_sessions: dict[str, list[np.ndarray]] = {}
    touch_sessions: dict[str, list[np.ndarray]] = {}
    accel_sessions: dict[str, list[np.ndarray]] = {}
    gyro_sessions: dict[str, list[np.ndarray]] = {}

    user_dirs = sorted(
        (d for d in Path(root_dir).iterdir() if d.is_dir() and d.name.isdigit()),
        key=lambda p: int(p.name),
    )
    for d in user_dirs:
        uid = d.name
        kb_path = d / f"{uid}_HandTablet_Keyboard_(Nexus9).csv"
        touch_path = d / f"{uid}_HandTablet_TouchEvent_(Nexus9).csv"
        accel_path = d / f"{uid}_HandTablet_Accelerometer_(Nexus9).csv"
        gyro_path = d / f"{uid}_HandTablet_Gyroscope_(Nexus9).csv"
        if not (kb_path.exists() and touch_path.exists()
                and accel_path.exists() and gyro_path.exists()):
            continue

        ks_events = _read_keystrokes(kb_path)
        if not ks_events:
            continue
        touch_events = _read_touch(touch_path)
        accel_events = _read_imu(accel_path)
        gyro_events = _read_imu(gyro_path)

        ks_arr, ks_times = _extract_keystroke_features(ks_events)
        touch_arr = _extract_touch_features(touch_events)
        touch_times = [e[0] for e in touch_events]
        accel_arr = _extract_imu_features(accel_events)
        accel_times = [e[0] for e in accel_events]
        gyro_arr = _extract_imu_features(gyro_events)
        gyro_times = [e[0] for e in gyro_events]

        chunks = _chop_paired(
            [
                (ks_arr, ks_times),
                (touch_arr, touch_times),
                (accel_arr, accel_times),
                (gyro_arr, gyro_times),
            ],
            n_sessions=n_sessions_per_user,
            min_events=min_events_per_session,
        )
        if not chunks:
            continue
        keystroke_sessions[uid] = [c[0] for c in chunks]
        touch_sessions[uid] = [c[1] for c in chunks]
        accel_sessions[uid] = [c[2] for c in chunks]
        gyro_sessions[uid] = [c[3] for c in chunks]

    return keystroke_sessions, touch_sessions, accel_sessions, gyro_sessions
