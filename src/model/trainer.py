import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.data.triplet_sampler import TripletKeystrokeDataset
from src.model.losses import MINING_STRATEGIES, triplet_loss
from src.model.transformer_encoder import TransformerBiEncoder


class Trainer:
    """Training loop for Transformer Bi-encoder with Triplet Loss.

    Supports subject-disjoint splits by accepting separate train and
    validation sessions dicts. Validation loss is computed against the
    val sessions; pass val_sessions=None to fall back to training-set
    eval (in-sample loss).
    """

    def __init__(
        self,
        model: TransformerBiEncoder,
        sessions: dict[str, list[np.ndarray]],
        sequence_length: int,
        batch_size: int,
        learning_rate: float,
        triplet_margin: float,
        device: str = "cuda",
        weight_decay: float = 0.0001,
        val_sessions: dict[str, list[np.ndarray]] | None = None,
        mining: str = "batch_all",
        scheduler_patience: int = 10,
        warmup_epochs: int = 0,
        warmup_mining: str = "batch_all",
        augment: bool = False,
        jitter_std: float = 0.02,
        feature_dropout_p: float = 0.0,
        time_stretch_std: float = 0.0,
        temperature: float = 0.07,
        balanced_batch: bool = False,
        num_users_per_batch: int = 8,
        num_windows_per_user: int = 8,
        lr_warmup_epochs: int = 0,
        lr_schedule: str = "plateau",
        total_epochs: int = 50,
    ) -> None:
        if mining not in MINING_STRATEGIES:
            raise ValueError(
                f"mining must be one of {MINING_STRATEGIES}, got {mining!r}"
            )
        if warmup_mining not in MINING_STRATEGIES:
            raise ValueError(
                f"warmup_mining must be one of {MINING_STRATEGIES}, got {warmup_mining!r}"
            )
        self.model = model.to(device)
        self.device = device
        self.triplet_margin = triplet_margin
        self.mining = mining
        self.temperature = temperature
        self.warmup_epochs = max(0, warmup_epochs)
        self.warmup_mining = warmup_mining
        self.sequence_length = sequence_length
        self.train_sessions = sessions
        self.val_sessions = val_sessions
        self.balanced_batch = balanced_batch

        if balanced_batch:
            from src.data.balanced_sampler import (
                BalancedBatchSampler,
                WindowKeystrokeDataset,
            )
            self.dataset = WindowKeystrokeDataset(
                sessions, sequence_length,
                augment=augment, jitter_std=jitter_std,
            )
            # steps_per_epoch cap (2026-07-03): the accel/gyro tablet window
            # sets are huge, so the default num_batches (len(dataset)//(K*M))
            # makes one epoch take ~50 min and 30 epochs infeasible (multi-day).
            # BBMAS_STEPS_PER_EPOCH caps batches/epoch; each epoch still draws
            # a fresh random subsample, so training progresses while epochs stay
            # short. Unset => original full-dataset behaviour.
            _spe = os.environ.get("BBMAS_STEPS_PER_EPOCH")
            _spe = int(_spe) if _spe else None
            train_sampler = BalancedBatchSampler(
                self.dataset,
                num_users_per_batch=num_users_per_batch,
                num_windows_per_user=num_windows_per_user,
                num_batches=_spe,
            )
            # Default num_workers=0. Tested BBMAS_NUM_WORKERS=6 (2026-07-03):
            # it did NOT help -- the GPU stayed ~14% util because the bottleneck
            # is the main-process per-batch overhead over a very large window
            # set, not data-prep worker count; and each worker materialised a
            # copy of the in-memory dataset, ballooning RSS to ~22 GB (near-OOM
            # on a 23 GB box). Left as an opt-in env for other datasets only.
            _nw = int(os.environ.get("BBMAS_NUM_WORKERS", "0"))
            _dl_kw = dict(num_workers=_nw, pin_memory=True)
            if _nw > 0:
                _dl_kw["persistent_workers"] = True
                _dl_kw["prefetch_factor"] = 4
            self.dataloader = DataLoader(
                self.dataset, batch_sampler=train_sampler, **_dl_kw,
            )
            self.user_to_label = dict(self.dataset.user_to_label)
            if val_sessions is not None:
                self.val_dataset = WindowKeystrokeDataset(val_sessions, sequence_length)
                val_sampler = BalancedBatchSampler(
                    self.val_dataset,
                    num_users_per_batch=num_users_per_batch,
                    num_windows_per_user=num_windows_per_user,
                )
                _vnw = min(2, _nw)
                _vdl_kw = dict(num_workers=_vnw, pin_memory=True)
                if _vnw > 0:
                    _vdl_kw["persistent_workers"] = True
                self.val_dataloader = DataLoader(
                    self.val_dataset, batch_sampler=val_sampler, **_vdl_kw,
                )
                offset = len(self.user_to_label)
                for uid, lbl in self.val_dataset.user_to_label.items():
                    self.user_to_label[uid] = offset + lbl
            else:
                self.val_dataset = None
                self.val_dataloader = None
        else:
            self.dataset = TripletKeystrokeDataset(
                sessions, sequence_length,
                augment=augment, jitter_std=jitter_std,
                feature_dropout_p=feature_dropout_p,
                time_stretch_std=time_stretch_std,
            )
            self.dataloader = DataLoader(
                self.dataset,
                batch_size=batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=0,
            )

            self.user_to_label: dict[str, int] = {
                uid: idx for idx, uid in enumerate(sorted(sessions.keys()))
            }
            if val_sessions is not None:
                offset = len(self.user_to_label)
                for idx, uid in enumerate(sorted(val_sessions.keys())):
                    self.user_to_label[uid] = offset + idx
                self.val_dataset = TripletKeystrokeDataset(val_sessions, sequence_length)
                self.val_dataloader = DataLoader(
                    self.val_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    drop_last=False,
                    num_workers=0,
                )
            else:
                self.val_dataset = None
                self.val_dataloader = None

        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        if lr_schedule == "cosine":
            warmup = max(1, lr_warmup_epochs)

            def _lr_lambda(epoch_idx: int) -> float:
                """Linear warmup over `warmup` epochs, then cosine decay to 0.

                `epoch_idx` is 0-indexed (LambdaLR step counter).
                """
                if epoch_idx < warmup:
                    return (epoch_idx + 1) / warmup
                progress = (epoch_idx - warmup) / max(1, total_epochs - warmup)
                return 0.5 * (1.0 + math.cos(math.pi * progress))

            self.scheduler = LambdaLR(self.optimizer, _lr_lambda)
            self.lr_schedule = "cosine"
        elif lr_schedule == "plateau":
            self.scheduler = ReduceLROnPlateau(
                self.optimizer, mode="min", patience=scheduler_patience, factor=0.5,
            )
            self.lr_schedule = "plateau"
        else:
            raise ValueError(
                f"lr_schedule must be 'plateau' or 'cosine', got {lr_schedule!r}"
            )

    def _mining_for_epoch(self, epoch: int) -> str:
        """Return the mining strategy to use at `epoch` (1-indexed).

        For epochs 1..warmup_epochs we use `warmup_mining` (default
        batch_all) so the embeddings spread out on the unit sphere before
        the harder strategy kicks in. From epoch warmup_epochs+1 onward we
        switch to `self.mining`.
        """
        if epoch <= self.warmup_epochs:
            return self.warmup_mining
        return self.mining

    def _batch_loss(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
        anchor_users: list[str],
        neg_users: list[str],
        mining: str | None = None,
    ) -> tuple[torch.Tensor, int]:
        anchor = anchor.to(self.device)
        positive = positive.to(self.device)
        negative = negative.to(self.device)

        batch_inputs = torch.cat([anchor, positive, negative], dim=0)
        batch_labels = torch.tensor(
            [self.user_to_label[u] for u in anchor_users]
            + [self.user_to_label[u] for u in anchor_users]
            + [self.user_to_label[u] for u in neg_users],
            device=self.device,
        )
        embeddings = self.model(batch_inputs)
        return triplet_loss(
            embeddings, batch_labels,
            margin=self.triplet_margin,
            mining=mining if mining is not None else self.mining,
            temperature=self.temperature,
        )

    def _balanced_batch_loss(
        self,
        windows: torch.Tensor,
        labels: torch.Tensor,
        mining: str | None = None,
    ) -> tuple[torch.Tensor, int]:
        windows = windows.to(self.device)
        labels = labels.to(self.device)
        embeddings = self.model(windows)
        return triplet_loss(
            embeddings, labels,
            margin=self.triplet_margin,
            mining=mining if mining is not None else self.mining,
            temperature=self.temperature,
        )

    def train_one_epoch(self, epoch: int = 1) -> float:
        """Run one training epoch. Returns average loss.

        `epoch` is 1-indexed and used to pick the mining strategy when
        warmup_epochs is set.
        """
        self.model.train()
        active_mining = self._mining_for_epoch(epoch)
        total_loss = 0.0
        num_batches = 0

        if self.balanced_batch:
            for windows, labels in self.dataloader:
                loss, num_valid = self._balanced_batch_loss(
                    windows, labels, mining=active_mining,
                )
                if num_valid > 0:
                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                total_loss += loss.item()
                num_batches += 1
        else:
            for anchor, positive, negative, anchor_users, neg_users in self.dataloader:
                loss, num_valid = self._batch_loss(
                    anchor, positive, negative, anchor_users, neg_users,
                    mining=active_mining,
                )
                if num_valid > 0:
                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        if self.lr_schedule == "cosine":
            self.scheduler.step()
        else:
            self.scheduler.step(avg_loss)
        return avg_loss

    @torch.no_grad()
    def evaluate(self) -> float:
        """Average loss on the val set, or train set if no val."""
        self.model.eval()
        loader = self.val_dataloader if self.val_dataloader is not None else self.dataloader
        total_loss = 0.0
        num_batches = 0

        if self.balanced_batch:
            for windows, labels in loader:
                loss, _ = self._balanced_batch_loss(windows, labels)
                total_loss += loss.item()
                num_batches += 1
        else:
            for anchor, positive, negative, anchor_users, neg_users in loader:
                loss, _ = self._batch_loss(
                    anchor, positive, negative, anchor_users, neg_users,
                )
                total_loss += loss.item()
                num_batches += 1

        return total_loss / max(num_batches, 1)

    def save_checkpoint(self, path: Path) -> None:
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )

    def load_checkpoint(self, path: Path) -> None:
        checkpoint = torch.load(path, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
