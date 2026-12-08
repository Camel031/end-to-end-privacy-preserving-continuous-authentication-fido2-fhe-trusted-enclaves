"""HMOG smartphone continuous-authentication loader (real cross-session).

Source: Sitova et al., "HMOG: New Behavioral Biometric Features for Continuous
Authentication of Smartphone Users", IEEE TIFS 11(5):877-892, 2016
(DOI 10.1109/TIFS.2015.2506542; preprint arXiv:1501.01199). Data licensed for
non-commercial research/education only; raw data is NOT committed.

Unlike ``bbmas_tablet_loader`` (which chops ONE continuous recording into
equal-time *pseudo*-sessions on a union timeline), HMOG ships 24 genuinely
separate sessions per subject (8 reading + 8 writing + 8 map-navigation, each
sitting or walking, collected over multiple days). We therefore use the REAL
session folders as the session units. That is the entire point of switching to
HMOG: real cross-session domain shift and ~100 subjects of statistical power,
not correlated pseudo-sessions.

On-disk layout (verified against the bundled ``data_description.pdf``)::

    <root>/<subjectID>/<subjectID>_session_<n>/{Accelerometer,Gyroscope,
        Magnetometer,TouchEvent,KeyPressEvent,OneFingerTouchEvent,...}.csv
        + Activity.csv

All CSVs have NO header row (read with no header skip).

Per-file columns used here (from data_description.pdf):
  - Accelerometer/Gyroscope.csv (7): Systime_ms, EventTime_ns, ActivityID,
        X, Y, Z, Phone_orientation. We use EventTime (ns) as the sensor clock
        (a clean ~100 Hz grid; Systime is coarse/batched) and keep raw X/Y/Z.
        Accel X/Y/Z is gravity-subtracted (linear acceleration).
  - TouchEvent.csv (11): Systime, EventTime, ActivityID, Pointer_count,
        PointerID, ActionID, X, Y, Pressure, Contact_size, Phone_orientation.
        ActionID {0,5}=DOWN, 2=MOVE, {1,6}=UP.
  - OneFingerTouchEvent.csv (11): Systime, PressTime, ActivityID, TapID,
        Tap_type, Action_type, X, Y, Pressure, Contact_size, Phone_orientation.
        Action_type 0=DOWN, 1=UP, 2=MOVE. Same column offsets for the fields we
        read (action=5, x=6, y=7, pressure=8, size=9), so one reader serves both
        touch sources; the touch source is selectable via ``touch_source``.
  - KeyPressEvent.csv (6): Systime_ms, PressTime, PressType(0=down,1=up),
        ActivityID, KeyID, Phone_orientation. Empty in reading/map sessions.
  - Activity.csv (10): ..., Gesture_scenario(col7, 1=Sit/2=Walk),
        TaskID(col8), ContentID(col9). Writing TaskIDs = {3,9,15,21} (Write+Sit)
        and {4,10,16,22} (Write+Walk). The folder name does NOT encode the task.

Output schema (mirrors bbmas_tablet_loader so the whole downstream pipeline --
window_sessions, fit_scaler/transform_sessions, BalancedBatchSampler,
TransformerBiEncoder, the 4-modal fused-EER matcher -- runs unchanged):
  - keystroke (n, 5): [hold, inter, press_lat, release_lat, key_id]
        Same timing convention and caps as bbmas_loader (seconds, clipped).
        ``key_id`` is the Android KeyID mapped into a fixed vocab (id 0 = PAD).
  - touch     (n, 6): [dt_norm, dx_norm, dy_norm, pressure, contact_size,
        touch_state_id]. dt/dx/dy use the same log-scale normalisation as the
        tablet loader; pressure and contact_size are kept RAW (the downstream
        train-only MinMaxScaler handles their scaling). ``touch_state_id`` is
        1=down, 2=move, 3=up (the categorical passthrough column, kept LAST).
  - accel     (n, 4): [dt_norm, ax, ay, az]
  - gyro      (n, 4): [dt_norm, gx, gy, gz]
        Raw axes kept as-is; the downstream MinMaxScaler fits on the train split.

All four dicts share identical user keys and identical per-user session ordering,
so element ``i`` of each dict is the SAME real session paired across modalities.
A session is kept only when EVERY requested modality meets its minimum-event
threshold, so the four solo encoders train on one aligned session set and the
fused eval stays consistent.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from src.data.bbmas_loader import (
    _HOLD_CAP_S,
    _INTER_CAP_S,
    _PRESS_LAT_CAP_S,
)
from src.data.bbmas_tablet_loader import (
    _norm_dt,
    _norm_d,
    _touch_state_for,
    TOUCH_STATE_VOCAB_SIZE,
)

# csv can choke on the occasional very long field in the gesture files.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

# ---- task taxonomy (data_description.pdf) -----------------------------------
WRITING_TASK_IDS = {3, 9, 15, 21, 4, 10, 16, 22}   # Write+Sit, Write+Walk
READING_TASK_IDS = {1, 7, 13, 19, 2, 8, 14, 20}
MAP_TASK_IDS = {5, 11, 17, 23, 6, 12, 18, 24}


def _session_task(activity_path: Path) -> str | None:
    """Return 'writing' | 'reading' | 'map' from a session's Activity.csv.

    Uses the majority TaskID (col 8) across the activity rows. Returns None
    when Activity.csv is missing/unreadable.
    """
    if not activity_path.exists():
        return None
    counts: dict[str, int] = {"writing": 0, "reading": 0, "map": 0}
    with open(activity_path, newline="") as f:
        for r in csv.reader(f):
            if len(r) < 9:
                continue
            try:
                tid = int(float(r[8]))
            except ValueError:
                continue
            if tid in WRITING_TASK_IDS:
                counts["writing"] += 1
            elif tid in READING_TASK_IDS:
                counts["reading"] += 1
            elif tid in MAP_TASK_IDS:
                counts["map"] += 1
    if not any(counts.values()):
        return None
    return max(counts, key=counts.get)


# ---- keystroke vocab: fixed KeyID mapping -----------------------------------
# In HMOG, KeyID is (empirically, verified in the coverage scan) the ASCII code
# of the character for printable keys (32=space, 97-122=a-z, 46='.', ...) plus a
# few NEGATIVE codes for special keys (notably -5 = backspace/delete, the 2nd
# most frequent key). id 0 is reserved for PAD. We map printable ASCII (32-126)
# to ids 1-95 and pack special / non-printable / negative codes into ids 96-127,
# so backspace and friends keep a distinct, deterministic slot. This value must
# equal ``key_vocab_size`` in the keystroke config.
HMOG_KEY_VOCAB_SIZE = 128


def _key_to_id(keycode: int) -> float:
    if 32 <= keycode <= 126:
        return float(keycode - 31)          # printable ASCII -> 1..95
    return float(96 + (abs(keycode) % 32))  # special keys (e.g. -5 backspace) -> 96..127


# ---- per-session CSV readers (HMOG columns; no header row) -------------------

def _read_imu_hmog(path: Path, decimate: int = 1) -> list[tuple[float, float, float, float]]:
    """Return ``(t_ms, x, y, z)`` rows sorted by time.

    Uses EventTime (col 1, nanoseconds) as the sensor clock, converted to ms.
    ``decimate`` keeps every k-th sample after sorting (100 Hz -> 100/k Hz).
    """
    rows: list[tuple[float, float, float, float]] = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            if len(r) < 6:
                continue
            try:
                t = float(r[1]) / 1e6  # EventTime ns -> ms
                x = float(r[3])
                y = float(r[4])
                z = float(r[5])
            except ValueError:
                continue
            rows.append((t, x, y, z))
    rows.sort(key=lambda e: e[0])
    if decimate > 1:
        rows = rows[::decimate]
    return rows


def _read_touch_hmog(path: Path) -> list[tuple[float, float, float, float, float, int]]:
    """Return ``(t_ms, x, y, pressure, size, state)`` rows sorted by time.

    Works for both TouchEvent.csv and OneFingerTouchEvent.csv: field offsets are
    action=5, x=6, y=7, pressure=8, contact_size=9, and Systime (col 0, ms) is
    the clock. Unknown action codes are skipped.
    """
    rows: list[tuple[float, float, float, float, float, int]] = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            if len(r) < 10:
                continue
            try:
                t = float(r[0])
                action = int(float(r[5]))
                x = float(r[6])
                y = float(r[7])
                pressure = float(r[8])
                size = float(r[9])
            except ValueError:
                continue
            state = _touch_state_for(action)
            if state is None:
                continue
            rows.append((t, x, y, pressure, size, state))
    rows.sort(key=lambda e: e[0])
    return rows


def _read_keystrokes_hmog(path: Path) -> list[tuple[float, int, int]]:
    """Return ``(t_ms, keycode, direction)`` rows sorted by time.

    direction 0 = finger down (press), 1 = finger up (release). Uses Systime
    (col 0, ms) as the clock.

    NOTE: the bundled data_description.pdf lists the KeyPressEvent columns as
    [Systime, PressTime, PressType, ActivityID, KeyID, orient], but the ACTUAL
    files have ActivityID and PressType swapped: the real order (verified against
    sample rows) is [Systime, PressTime, ActivityID, PressType, KeyID, orient].
    So PressType is col 3 and KeyID is col 4.
    """
    rows: list[tuple[float, int, int]] = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            if len(r) < 5:
                continue
            try:
                t = float(r[0])
                direction = int(float(r[3]))
                keycode = int(float(r[4]))
            except ValueError:
                continue
            rows.append((t, keycode, direction))
    rows.sort(key=lambda e: e[0])
    return rows


# ---- feature extraction -----------------------------------------------------

def _extract_keystroke_features(events: list[tuple[float, int, int]]) -> np.ndarray:
    """Pair press/release events into a ``(n, 5)`` array.

    Mirrors bbmas_tablet_loader._extract_keystroke_features (same caps and the
    ``release_lat = hold + inter`` convention) but maps the Android keycode via
    ``_key_to_id`` instead of a string vocab.
    """
    pending: dict[int, list[float]] = {}
    pairs: list[tuple[float, float, int]] = []
    for t, key, direction in events:
        if direction == 0:
            pending.setdefault(key, []).append(t)
        elif direction == 1 and pending.get(key):
            press_t = pending[key].pop(0)
            pairs.append((press_t, t, key))
    pairs.sort(key=lambda p: p[0])
    if not pairs:
        return np.zeros((0, 5), dtype=np.float32)

    feats = np.zeros((len(pairs), 5), dtype=np.float32)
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
        feats[i] = (hold, inter, press_lat, release_lat, _key_to_id(key))
        prev_press = press_t
        prev_release = release_t
    return feats


def _extract_touch_features(
    events: list[tuple[float, float, float, float, float, int]],
) -> np.ndarray:
    if not events:
        return np.zeros((0, 6), dtype=np.float32)
    rows = np.zeros((len(events), 6), dtype=np.float32)
    prev_t: float | None = None
    prev_x: float | None = None
    prev_y: float | None = None
    for i, (t, x, y, pressure, size, state) in enumerate(events):
        if prev_t is None:
            dt = 0.0
            dx = 0.0
            dy = 0.0
        else:
            dt = max(t - prev_t, 0.0)
            dx = x - prev_x
            dy = y - prev_y
        # pressure / contact_size kept RAW; downstream MinMaxScaler handles them.
        rows[i] = (_norm_dt(dt), _norm_d(dx), _norm_d(dy), pressure, size, float(state))
        prev_t = t
        prev_x = x
        prev_y = y
    return rows


def _extract_imu_features(events: list[tuple[float, float, float, float]]) -> np.ndarray:
    if not events:
        return np.zeros((0, 4), dtype=np.float32)
    rows = np.zeros((len(events), 4), dtype=np.float32)
    prev_t: float | None = None
    for i, (t, x, y, z) in enumerate(events):
        dt = 0.0 if prev_t is None else max(t - prev_t, 0.0)
        rows[i] = (_norm_dt(dt), x, y, z)
        prev_t = t
    return rows


# ---- public loader ----------------------------------------------------------

def load_hmog(
    root_dir: Path,
    n_sessions_per_user: int = 24,
    min_events_per_session: int = 16,
    task_filter: str | None = "writing",
    touch_source: str = "TouchEvent",
    imu_decimate: int = 4,
    min_imu_events: int = 200,
    min_sessions_per_user: int = 1,
) -> tuple[
    dict[str, list[np.ndarray]],
    dict[str, list[np.ndarray]],
    dict[str, list[np.ndarray]],
    dict[str, list[np.ndarray]],
]:
    """Load HMOG four-modality data using REAL sessions as the session units.

    Args:
        root_dir: directory containing per-subject folders named ``<id>/``
            (typically ``data/hmog/extracted/public_dataset``).
        n_sessions_per_user: cap on kept sessions per user (24 = use all).
        min_events_per_session: minimum rows for keystroke and touch to keep a
            session.
        task_filter: 'writing' restricts to writing sessions (the four-modal,
            keystroke-bearing set). None keeps every task (for a 3-modal all-task
            variant, drop keystroke downstream).
        touch_source: 'TouchEvent' (raw touch trajectory) or
            'OneFingerTouchEvent' (tap events); same reader.
        imu_decimate: keep every k-th IMU sample (4 -> ~25 Hz from ~100 Hz) to
            keep window counts and per-window wall-time tractable.
        min_imu_events: minimum IMU rows (post-decimation) to keep a session.

    Returns:
        Four dicts ``(keystroke, touch, accel, gyro)`` mapping ``user_id -> list
        of per-session arrays``. Identical user keys and session ordering across
        all four, so element ``i`` is the same real session paired across
        modalities. A session is dropped unless every modality meets its
        threshold.
    """
    keystroke_sessions: dict[str, list[np.ndarray]] = {}
    touch_sessions: dict[str, list[np.ndarray]] = {}
    accel_sessions: dict[str, list[np.ndarray]] = {}
    gyro_sessions: dict[str, list[np.ndarray]] = {}

    root = Path(root_dir)
    user_dirs = sorted(
        (d for d in root.iterdir() if d.is_dir() and d.name.isdigit()),
        key=lambda p: int(p.name),
    )
    for d in user_dirs:
        uid = d.name
        session_dirs = sorted(
            (s for s in d.iterdir() if s.is_dir() and s.name.startswith(uid + "_session_")),
            key=lambda p: int(p.name.rsplit("_", 1)[-1]),
        )
        ks_list: list[np.ndarray] = []
        touch_list: list[np.ndarray] = []
        accel_list: list[np.ndarray] = []
        gyro_list: list[np.ndarray] = []
        for s in session_dirs:
            if len(ks_list) >= n_sessions_per_user:
                break
            if task_filter is not None and _session_task(s / "Activity.csv") != task_filter:
                continue
            kb_path = s / "KeyPressEvent.csv"
            touch_path = s / f"{touch_source}.csv"
            accel_path = s / "Accelerometer.csv"
            gyro_path = s / "Gyroscope.csv"
            if not (kb_path.exists() and touch_path.exists()
                    and accel_path.exists() and gyro_path.exists()):
                continue

            ks_arr = _extract_keystroke_features(_read_keystrokes_hmog(kb_path))
            touch_arr = _extract_touch_features(_read_touch_hmog(touch_path))
            accel_arr = _extract_imu_features(_read_imu_hmog(accel_path, imu_decimate))
            gyro_arr = _extract_imu_features(_read_imu_hmog(gyro_path, imu_decimate))

            if (len(ks_arr) < min_events_per_session
                    or len(touch_arr) < min_events_per_session
                    or len(accel_arr) < min_imu_events
                    or len(gyro_arr) < min_imu_events):
                continue

            ks_list.append(ks_arr)
            touch_list.append(touch_arr)
            accel_list.append(accel_arr)
            gyro_list.append(gyro_arr)

        if len(ks_list) >= min_sessions_per_user:
            keystroke_sessions[uid] = ks_list
            touch_sessions[uid] = touch_list
            accel_sessions[uid] = accel_list
            gyro_sessions[uid] = gyro_list

    return keystroke_sessions, touch_sessions, accel_sessions, gyro_sessions
