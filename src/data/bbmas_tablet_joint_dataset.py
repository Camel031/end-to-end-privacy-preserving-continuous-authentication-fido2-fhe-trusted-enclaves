"""Paired 4-modality dataset for the BB-MAS tablet joint encoder.

Each dataset item is one paired (keystroke, touch, accel, gyro) sample
drawn from the SAME pseudo-session of one user. The four arrays are
windowed independently with a random start offset per modality so the
joint encoder sees a different alignment every epoch, but they all
come from the same session and therefore share the same user label.

We produce ONE sample per (user, session) pair on purpose:

  - BB-MAS tablet only has 117 users with ~10 pseudo-sessions each, so
    the total dataset is small. Yielding many windows per session
    inflates the apparent batch diversity but introduces strong
    correlation between in-batch positives (same session ⇒ same content),
    which is exactly what hurt earlier per-modality training runs.
  - One sample per session lets ``BalancedBatchSampler`` (K users × M
    sessions per user) deliver genuinely independent positives.
  - Augmentation (jitter on continuous channels, feature dropout) at
    item-fetch time still gives the model variation across epochs.

The dataset is built AFTER per-modality scaler fitting in the training
script -- see :func:`fit_scaler` / :func:`transform_sessions`. We never
fit scalers inside the dataset because that would silently leak val/test
statistics into the train fit.
"""
from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.feature_engineer import pad_or_truncate


# Modality key order used everywhere in this module (and the model).
_MODALITY_KEYS: tuple[str, ...] = ("ks", "touch", "accel", "gyro")


class BBMASTabletJointDataset(Dataset):
    """Yield one paired 4-modality sample per (user, session) pair.

    Args:
        ks_sessions:    ``{user_id: list[np.ndarray]}`` of scaled keystroke
            sessions (last column = key id, untouched by the scaler).
        touch_sessions: same shape, scaled touch sessions.
        accel_sessions: same shape, scaled accel sessions.
        gyro_sessions:  same shape, scaled gyro sessions.
        ks_seq_len:     window length (in events) for the keystroke stream.
        touch_seq_len:  window length for the touch stream.
        accel_seq_len:  window length for the accelerometer stream.
        gyro_seq_len:   window length for the gyroscope stream.
        user_filter:    optional list of user ids to keep (used to apply
            a precomputed train/val/test split). If None, every user
            present in ALL FOUR modality dicts is kept.
        min_samples_per_user: drop a user if any modality has fewer than
            this many sessions. Default 2 so SupCon always has a positive.
        feature_dropout_p:   probability of zeroing out an entire feature
            COLUMN across the window. Applied independently per modality
            on continuous columns only (key/state ids are skipped).
        jitter_std:          additive Gaussian noise std on continuous
            channels of the accelerometer and gyroscope only. Applied
            after scaling, so std is in scaled feature units.
        train:               when True, item-fetch picks a random start
            offset and applies augmentation; when False, picks offset 0
            and skips augmentation (deterministic eval).
        seed:                base seed for per-call RNG. The per-item
            RNG is derived from ``(seed, idx, epoch)``-style mixing so
            the same idx never produces the same window twice across
            epochs.
        windows_per_session: replicate each (uid, sess) ``N`` times in the
            flat index, with each replica using a different RNG seed so
            it samples a different random window from the same session.
            Default 1 (one sample per session, original behaviour); set
            to ``>1`` to inflate effective dataset size when paired
            samples are scarce. Eval datasets should leave this at 1 to
            keep enumeration deterministic.
    """

    def __init__(
        self,
        ks_sessions: dict[str, list[np.ndarray]],
        touch_sessions: dict[str, list[np.ndarray]],
        accel_sessions: dict[str, list[np.ndarray]],
        gyro_sessions: dict[str, list[np.ndarray]],
        ks_seq_len: int,
        touch_seq_len: int,
        accel_seq_len: int,
        gyro_seq_len: int,
        user_filter: list[str] | None = None,
        min_samples_per_user: int = 2,
        feature_dropout_p: float = 0.0,
        jitter_std: float = 0.0,
        train: bool = True,
        seed: int = 0,
        windows_per_session: int = 1,
    ) -> None:
        super().__init__()
        self.seq_lens = {
            "ks": ks_seq_len,
            "touch": touch_seq_len,
            "accel": accel_seq_len,
            "gyro": gyro_seq_len,
        }
        self.feature_dropout_p = float(feature_dropout_p)
        self.jitter_std = float(jitter_std)
        self.train = train
        self.seed = int(seed)
        if windows_per_session < 1:
            raise ValueError(
                f"windows_per_session must be >= 1, got {windows_per_session}"
            )
        self.windows_per_session = int(windows_per_session)

        # Find users present in ALL four modality dicts. The loader emits
        # parallel session lists so the per-user session counts are
        # identical across modalities, but guard defensively in case a
        # downstream filter dropped a modality.
        all_users = (
            set(ks_sessions.keys())
            & set(touch_sessions.keys())
            & set(accel_sessions.keys())
            & set(gyro_sessions.keys())
        )
        if user_filter is not None:
            all_users = all_users & set(user_filter)

        self.sessions: dict[str, dict[str, list[np.ndarray]]] = {}
        for uid in sorted(all_users):
            ks_list = ks_sessions[uid]
            touch_list = touch_sessions[uid]
            accel_list = accel_sessions[uid]
            gyro_list = gyro_sessions[uid]
            n_sess = min(
                len(ks_list), len(touch_list),
                len(accel_list), len(gyro_list),
            )
            if n_sess < min_samples_per_user:
                continue
            self.sessions[uid] = {
                "ks": ks_list[:n_sess],
                "touch": touch_list[:n_sess],
                "accel": accel_list[:n_sess],
                "gyro": gyro_list[:n_sess],
            }

        self.user_ids: list[str] = sorted(self.sessions.keys())
        self.user_to_label: dict[str, int] = {
            u: i for i, u in enumerate(self.user_ids)
        }

        # Flat index of (uid, session_idx, window_replica_idx). Each
        # (user, session) is replicated ``windows_per_session`` times so
        # the model gets that many different random window views of the
        # same physical recording per epoch.
        self._index: list[tuple[str, int, int]] = []
        for uid in self.user_ids:
            n = len(self.sessions[uid]["ks"])
            for s in range(n):
                for w in range(self.windows_per_session):
                    self._index.append((uid, s, w))

    def __len__(self) -> int:
        return len(self._index)

    def windows_per_user(self) -> dict[str, list[int]]:
        """``user_id -> [dataset indices belonging to this user]``.

        Required by ``BalancedBatchSampler`` (sapimouse/aalto pattern).
        """
        out: dict[str, list[int]] = {u: [] for u in self.user_ids}
        for i, (uid, _, _) in enumerate(self._index):
            out[uid].append(i)
        return out

    def _sample_window(
        self,
        arr: np.ndarray,
        seq_len: int,
        rng: random.Random,
    ) -> np.ndarray:
        """Random-offset slice + pad of one modality session.

        The session may be shorter than ``seq_len`` (already padded by
        the loader's session chopping when the last partial chunk is
        kept). In that case offset is forced to 0 and the trailing
        rows stay zero, which the encoder treats as padding.
        """
        n = arr.shape[0]
        if n <= seq_len:
            return pad_or_truncate(arr, seq_len)
        if self.train:
            max_start = n - seq_len
            start = rng.randint(0, max_start)
        else:
            start = 0
        return arr[start:start + seq_len].copy()

    def _augment(
        self,
        win: np.ndarray,
        modality: str,
        rng: random.Random,
    ) -> np.ndarray:
        """Apply training-time augmentation to one windowed array.

        Only used when ``self.train`` is True. We mutate a copy and
        return it; the original session array is left untouched.
        """
        out = win  # already a copy because _sample_window calls .copy().
        n_cols = out.shape[1]

        # Identify which columns are categorical (last column when the
        # modality has a vocab > 0). Augmentation must skip those so a
        # noise tick does not turn key_id=27 into key_id=27.something
        # which then quantises to a different key on the embedding lookup.
        has_cat = modality in {"ks", "touch"}
        cont_cols = n_cols - 1 if has_cat else n_cols

        if self.jitter_std > 0.0 and modality in {"accel", "gyro"}:
            # Jitter is applied to continuous IMU streams only. The
            # keystroke/touch streams already mix timing with a discrete
            # key id and we do not want to noise the timing alone.
            noise = np.random.normal(
                loc=0.0, scale=self.jitter_std,
                size=(out.shape[0], cont_cols),
            ).astype(out.dtype)
            out = out.copy()
            out[:, :cont_cols] = out[:, :cont_cols] + noise

        if self.feature_dropout_p > 0.0 and cont_cols > 0:
            # Drop an entire feature COLUMN across the whole window with
            # probability feature_dropout_p. Picks at most one column per
            # call so the model still sees most features; this matches
            # the per-modality train.py augmentation pattern.
            if rng.random() < self.feature_dropout_p:
                drop_col = rng.randint(0, cont_cols - 1)
                out = out.copy()
                out[:, drop_col] = 0.0

        return out

    def __getitem__(
        self, idx: int,
    ) -> dict[str, torch.Tensor | int]:
        uid, sess_idx, w_idx = self._index[idx]
        # Per-item RNG so different epochs sample different offsets even
        # when DataLoader workers are seeded the same way at startup.
        # Mixing in ``w_idx`` makes replicas of the same (uid, sess)
        # land on different window offsets when windows_per_session > 1.
        rng = random.Random((self.seed, idx, sess_idx, w_idx))

        out: dict[str, torch.Tensor | int] = {}
        for m in _MODALITY_KEYS:
            arr = self.sessions[uid][m][sess_idx]
            win = self._sample_window(arr, self.seq_lens[m], rng)
            if self.train:
                win = self._augment(win, m, rng)
            out[m] = torch.from_numpy(np.ascontiguousarray(win, dtype=np.float32))
        out["user_id"] = self.user_to_label[uid]
        return out
