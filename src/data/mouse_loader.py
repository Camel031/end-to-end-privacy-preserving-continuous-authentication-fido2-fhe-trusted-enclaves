"""Mouse-dynamics dataset loader for Sapimouse + Balabit.

Both datasets have CSV-per-session files with nearly identical schemas:

    Sapimouse: client timestamp(ms), button, state, x, y
    Balabit  : record timestamp(s), client timestamp(s), button, state, x, y

We parse them into a uniform list of action sub-sequences per user. An
"action" is a stretch of mouse events between two long idle gaps (>1 s
default), so a single session of mouse activity is segmented into many
shorter movement bursts. Each action becomes one variable-length
feature array that the downstream `window_sessions` machinery then
slices into fixed-length training windows, the same shape the keystroke
pipeline produces.

Feature vector per event (7 dims):

    [dt_ms_norm, dx_norm, dy_norm, speed_norm, angle_sin, angle_cos,
     button_state_id]

    dt_ms_norm   : log(1 + dt_ms) / log(1 + 1000)   ~ [0, ~1]
    dx_norm, dy_norm : sign(d) * log1p(|d|) / log1p(2000) ~ [-1, +1]
    speed_norm   : log(1 + speed_px_per_ms) / log(11) ~ [0, ~1]
    angle_sin/cos: sin/cos of atan2(dy, dx); zero when dt==0 or no move
    button_state_id : integer category in [0, 6], to be looked up via
                      nn.Embedding (use passthrough_columns=(6,) in
                      feature_engineer)

Categorical button_state vocabulary, chosen to cover both datasets.
We deliberately leave id 0 unused so that a real event row is never
identically zero (the encoder treats all-zero rows as padding -- see
TransformerBiEncoder.forward `is_padding = ~x.any(dim=-1)`). With this
1-based scheme the 7th feature is always >= 1 for real events and 0
only on padded slots that the window sampler emits at the tail of an
action.

    0  PAD / reserved     (window_sampler tail padding)
    1  NoButton-Move      (default, dominant ~80%)
    2  Left-Move          (Balabit emits this; Sapimouse never does)
    3  Left-Pressed
    4  Left-Released
    5  Left-Drag
    6  Right-Pressed / Right-Released / Right-Drag (merged)
    7  Other / Unknown

This is the mouse analogue of the Aalto keystroke loader's ASCII
embedding column; the model uses an `nn.Embedding(8, d_model)` for it
when ``mouse_event_vocab_size=8`` is set in the model config.
"""
from __future__ import annotations

import csv
import math
import random
from pathlib import Path

import numpy as np


# ---- categorical vocabulary --------------------------------------------------

# 0 is reserved for padding; real ids run 1..7 inclusive.
BUTTON_STATE_VOCAB_SIZE = 8

_BUTTON_STATE_MAP: dict[tuple[str, str], int] = {
    ("NoButton", "Move"): 1,
    ("Left", "Move"): 2,
    ("Left", "Pressed"): 3,
    ("Left", "Released"): 4,
    ("Left", "Drag"): 5,
    ("Right", "Pressed"): 6,
    ("Right", "Released"): 6,
    ("Right", "Drag"): 6,
    ("Right", "Move"): 6,
}


def _button_state_id(button: str, state: str) -> int:
    return _BUTTON_STATE_MAP.get((button, state), 7)


# ---- feature transforms ------------------------------------------------------

_LOG_DT_DENOM = math.log1p(1000.0)       # dt up to 1 s saturates roughly at 1
_LOG_D_DENOM = math.log1p(2000.0)        # ~screen-diagonal-sized jumps saturate
_LOG_SPEED_DENOM = math.log1p(10.0)      # 10 px/ms ≈ flick gesture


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


# ---- core action splitter ----------------------------------------------------

def _events_to_actions(
    events: list[tuple[float, int, int, int]],  # (t_ms, x, y, bs_id)
    action_gap_ms: float = 1000.0,
    min_action_events: int = 8,
) -> list[np.ndarray]:
    """Split a session's raw events into action sub-sequences.

    A gap of >= ``action_gap_ms`` between consecutive client timestamps
    starts a new action. Actions shorter than ``min_action_events`` are
    dropped (too little signal to learn from).
    """
    if not events:
        return []
    actions: list[list[np.ndarray]] = []
    cur: list[np.ndarray] = []
    prev_t: float | None = None
    prev_x: float | None = None
    prev_y: float | None = None
    for t_ms, x, y, bs_id in events:
        if prev_t is None:
            dt = 0.0
            dx = 0.0
            dy = 0.0
        else:
            dt = t_ms - prev_t
            dx = float(x - prev_x)
            dy = float(y - prev_y)
        if dt < 0.0:
            # Clock jumped backwards (a couple of Sapimouse sessions do
            # this once or twice); start a new action from this event.
            if len(cur) >= min_action_events:
                actions.append(cur)
            cur = []
            dt = 0.0
            dx = 0.0
            dy = 0.0
        elif dt >= action_gap_ms and prev_t is not None:
            if len(cur) >= min_action_events:
                actions.append(cur)
            cur = []
            dt = 0.0
            dx = 0.0
            dy = 0.0

        if dt > 0.0 and (dx != 0.0 or dy != 0.0):
            angle = math.atan2(dy, dx)
            ang_sin = math.sin(angle)
            ang_cos = math.cos(angle)
        else:
            ang_sin = 0.0
            ang_cos = 0.0

        cur.append(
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
        prev_t = t_ms
        prev_x = x
        prev_y = y
    if len(cur) >= min_action_events:
        actions.append(cur)

    return [np.stack(a, axis=0) for a in actions]


# ---- Sapimouse loader -------------------------------------------------------

def _load_sapimouse_session(path: Path) -> list[tuple[float, int, int, int]]:
    events: list[tuple[float, int, int, int]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                t_ms = float(row["client timestamp"])
                x = int(float(row["x"]))
                y = int(float(row["y"]))
            except (KeyError, TypeError, ValueError):
                continue
            bs_id = _button_state_id(row.get("button", ""), row.get("state", ""))
            events.append((t_ms, x, y, bs_id))
    return events


def load_sapimouse(
    root_dir: Path,
    max_users: int | None = None,
    min_actions_per_user: int = 4,
    action_gap_ms: float = 1000.0,
    min_action_events: int = 16,
    seed: int = 0,
) -> dict[str, list[np.ndarray]]:
    """Load Sapimouse users into ``{user_id: [action_array, ...]}``.

    Args:
        root_dir: path to the extracted ``sapimouse/`` directory
            containing ``userN/session_*.csv`` files.
        max_users: random-subsample cap (after the min_actions filter).
        min_actions_per_user: drop users with fewer actions than this.
        action_gap_ms: gap (ms) between events that starts a new action.
        min_action_events: minimum events in a kept action.
        seed: RNG seed for the subsample.
    """
    rng = random.Random(seed)
    user_dirs = [d for d in sorted(root_dir.iterdir()) if d.is_dir()]
    rng.shuffle(user_dirs)

    out: dict[str, list[np.ndarray]] = {}
    for ud in user_dirs:
        all_events: list[tuple[float, int, int, int]] = []
        for sess in sorted(ud.iterdir()):
            if not sess.is_file() or sess.suffix != ".csv":
                continue
            all_events.extend(_load_sapimouse_session(sess))
        actions = _events_to_actions(
            all_events,
            action_gap_ms=action_gap_ms,
            min_action_events=min_action_events,
        )
        if len(actions) < min_actions_per_user:
            continue
        out[ud.name] = actions
        if max_users is not None and len(out) >= max_users:
            break
    return out


# ---- Balabit loader ---------------------------------------------------------

def _load_balabit_session(path: Path) -> list[tuple[float, int, int, int]]:
    events: list[tuple[float, int, int, int]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                # Balabit uses seconds; convert to ms for parity with
                # Sapimouse. Prefer client timestamp; record timestamp
                # is the network-monitor view which has higher latency.
                t_ms = float(row["client timestamp"]) * 1000.0
                x = int(float(row["x"]))
                y = int(float(row["y"]))
            except (KeyError, TypeError, ValueError):
                continue
            bs_id = _button_state_id(row.get("button", ""), row.get("state", ""))
            events.append((t_ms, x, y, bs_id))
    return events


def load_balabit(
    root_dir: Path,
    split: str = "training_files",
    max_users: int | None = None,
    min_actions_per_user: int = 4,
    action_gap_ms: float = 1000.0,
    min_action_events: int = 16,
    seed: int = 0,
) -> dict[str, list[np.ndarray]]:
    """Load Balabit users into ``{user_id: [action_array, ...]}``.

    ``split`` is ``"training_files"`` or ``"test_files"``; the dataset
    ships both, with the same 10 user IDs (sessions inside differ).
    """
    rng = random.Random(seed)
    base = root_dir / split
    user_dirs = [d for d in sorted(base.iterdir()) if d.is_dir()]
    rng.shuffle(user_dirs)

    out: dict[str, list[np.ndarray]] = {}
    for ud in user_dirs:
        all_events: list[tuple[float, int, int, int]] = []
        for sess in sorted(ud.iterdir()):
            if not sess.is_file():
                continue
            all_events.extend(_load_balabit_session(sess))
        actions = _events_to_actions(
            all_events,
            action_gap_ms=action_gap_ms,
            min_action_events=min_action_events,
        )
        if len(actions) < min_actions_per_user:
            continue
        out[ud.name] = actions
        if max_users is not None and len(out) >= max_users:
            break
    return out
