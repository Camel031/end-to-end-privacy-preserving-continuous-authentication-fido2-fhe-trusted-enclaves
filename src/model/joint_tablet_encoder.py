"""Joint cross-modal Transformer for BB-MAS tablet (Nexus 9) sessions.

Extends :class:`src.model.joint_encoder.JointKMTEncoder` from two
modalities (keystroke + mouse) to the four paired modalities that
BB-MAS tablet exposes synchronously on a single device:

  - keystroke  (5 features, last col = key id, vocab ~89 + PAD)
  - touch      (6 features, last col = touch_state, vocab = 4)
  - accel      (4 features, continuous, no embedding)
  - gyro       (4 features, continuous, no embedding)

Architecture sketch:

    +----------------+   +----------------+   +----------------+   +----------------+
    | ks   proj+emb  |   | touch proj+emb |   | accel  proj    |   | gyro   proj    |
    +-------+--------+   +-------+--------+   +-------+--------+   +-------+--------+
            |                    |                    |                    |
        + modality 0         + modality 1         + modality 2         + modality 3
            |                    |                    |                    |
        + sinusoidal PE      + sinusoidal PE      + sinusoidal PE      + sinusoidal PE
            |                    |                    |                    |
            +---------- concat along sequence dim -------------------------+
                                            |
                            joint Transformer encoder stack (n_layers)
                                            |
                                masked mean pool (skip pad rows)
                                            |
                                        fc -> L2 normalise
                                            |
                                     embedding (B, embedding_dim)

A learned 4-token modality embedding is added (not concatenated) so the
shared self-attention always knows which stream each slot is from. The
sinusoidal positional encoding is shared across modalities because the
modality token disambiguates the streams, and sharing lets the model
learn cross-modal temporal alignment naturally.

Why pretraining the projections matters: per-modality TransformerBiEncoder
checkpoints already know how to encode their own modality's features.
Initialising the projection+embedding rows of this joint encoder from
those checkpoints means the cross-modal layers are the only thing
trained from scratch, which was the trick that turned KMT joint
training from "fails to converge" to "drops paired EER from 13% to 6%".
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from src.model.transformer_encoder import SinusoidalPositionalEncoding


# Modality token indices. Order matters: load_modality_pretrains and the
# forward call rely on this fixed mapping when loading checkpoints.
_MOD_KS: int = 0
_MOD_TOUCH: int = 1
_MOD_ACCEL: int = 2
_MOD_GYRO: int = 3
_NUM_MODALITIES: int = 4


class JointTabletEncoder(nn.Module):
    """Cross-modal joint encoder over 4 paired tablet modalities.

    Args:
        ks_num_features: number of keystroke feature columns (5).
        ks_vocab_size: keystroke vocab size including PAD slot; 0 disables
            the embedding and projects all 5 columns linearly.
        touch_num_features: number of touch feature columns (6).
        touch_vocab_size: touch_state vocab size (4). 0 disables embedding.
        accel_num_features: number of accelerometer feature columns (4).
        accel_vocab_size: continuous, expected 0.
        gyro_num_features: number of gyroscope feature columns (4).
        gyro_vocab_size: continuous, expected 0.
        d_model: Transformer hidden state dimensionality.
        n_heads: number of attention heads.
        n_layers: depth of the joint Transformer encoder stack.
        d_ff: feed-forward dim inside each Transformer layer.
        dropout: attention/FFN dropout probability.
        embedding_dim: dimensionality of the L2-normalised output.
    """

    def __init__(
        self,
        ks_num_features: int,
        ks_vocab_size: int,
        touch_num_features: int,
        touch_vocab_size: int,
        accel_num_features: int,
        accel_vocab_size: int,
        gyro_num_features: int,
        gyro_vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        dropout: float,
        embedding_dim: int,
    ) -> None:
        super().__init__()
        self.ks_vocab_size = ks_vocab_size
        self.touch_vocab_size = touch_vocab_size
        self.accel_vocab_size = accel_vocab_size
        self.gyro_vocab_size = gyro_vocab_size

        # Per-modality input projections. If a modality has a categorical
        # column (last index), split it off into an Embedding and project
        # only the remaining columns linearly, summing the two streams
        # before positional encoding (same trick as TransformerBiEncoder).
        self.ks_proj, self.ks_key_emb = self._build_proj(
            ks_num_features, ks_vocab_size, d_model,
        )
        self.touch_proj, self.touch_key_emb = self._build_proj(
            touch_num_features, touch_vocab_size, d_model,
        )
        self.accel_proj, self.accel_key_emb = self._build_proj(
            accel_num_features, accel_vocab_size, d_model,
        )
        self.gyro_proj, self.gyro_key_emb = self._build_proj(
            gyro_num_features, gyro_vocab_size, d_model,
        )

        # 4-token modality embedding, added (not concatenated) to every
        # position so attention always knows which stream each slot is from.
        self.modality_emb = nn.Embedding(_NUM_MODALITIES, d_model)
        nn.init.normal_(self.modality_emb.weight, mean=0.0, std=0.1)

        # Shared sinusoidal PE: cheap, and the modality token already
        # disambiguates streams; sharing lets the joint stack learn
        # cross-modal temporal alignment naturally.
        self.positional_encoding = SinusoidalPositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers,
        )

        self.fc = nn.Linear(d_model, embedding_dim)

    @staticmethod
    def _build_proj(
        num_features: int,
        vocab_size: int,
        d_model: int,
    ) -> tuple[nn.Linear, Optional[nn.Embedding]]:
        """Build (projection, optional categorical embedding) for a modality.

        Mirrors :class:`TransformerBiEncoder._build` exactly so the
        loaded checkpoint state-dict keys line up bit-for-bit.
        """
        if vocab_size > 0:
            proj = nn.Linear(num_features - 1, d_model)
            emb = nn.Embedding(vocab_size, d_model)
            # std=0.1 keeps the embedding magnitude comparable to the
            # Linear projection of [0,1] timing inputs at init. Default
            # N(0, 1) would dwarf the timing signal and waste 5+ epochs
            # un-doing the imbalance.
            nn.init.normal_(emb.weight, mean=0.0, std=0.1)
            return proj, emb
        proj = nn.Linear(num_features, d_model)
        return proj, None

    def load_modality_pretrains(
        self,
        ks_ckpt: Path | str | None,
        touch_ckpt: Path | str | None,
        accel_ckpt: Path | str | None,
        gyro_ckpt: Path | str | None,
        device: str = "cpu",
    ) -> None:
        """Init the per-modality projections from single-modality checkpoints.

        Each argument can be ``None`` to skip that modality (useful when
        a per-modality checkpoint has not been trained yet -- e.g. gyro
        on a first pass). For modalities that have a categorical
        embedding (keystroke, touch), the ``key_embedding`` weights are
        copied across too.

        The Transformer stack, modality token, and final FC are left at
        random init; from-scratch joint training failed on small paired
        datasets because too few samples are available to learn both
        modality-specific features AND cross-modal attention at once.
        Loading the projections leaves only the cross-modal layers to
        be learned from scratch.
        """
        self._load_one(
            ks_ckpt, self.ks_proj, self.ks_key_emb, self.ks_vocab_size, device,
        )
        self._load_one(
            touch_ckpt, self.touch_proj, self.touch_key_emb,
            self.touch_vocab_size, device,
        )
        self._load_one(
            accel_ckpt, self.accel_proj, self.accel_key_emb,
            self.accel_vocab_size, device,
        )
        self._load_one(
            gyro_ckpt, self.gyro_proj, self.gyro_key_emb,
            self.gyro_vocab_size, device,
        )

    @staticmethod
    def _load_one(
        ckpt_path: Path | str | None,
        proj: nn.Linear,
        key_emb: Optional[nn.Embedding],
        vocab_size: int,
        device: str,
    ) -> None:
        """Copy ``feature_projection`` (+ optional ``key_embedding``) weights."""
        if ckpt_path is None:
            return
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        if "model_state_dict" not in state:
            raise KeyError(
                f"checkpoint {ckpt_path} has no 'model_state_dict' key; "
                f"available keys: {list(state.keys())}"
            )
        src = state["model_state_dict"]
        if "feature_projection.weight" not in src:
            raise KeyError(
                f"checkpoint {ckpt_path} is missing 'feature_projection.weight'; "
                f"got keys: {list(src.keys())[:10]}"
            )
        with torch.no_grad():
            proj.weight.copy_(src["feature_projection.weight"])
            proj.bias.copy_(src["feature_projection.bias"])
            if vocab_size > 0 and key_emb is not None:
                if "key_embedding.weight" in src:
                    key_emb.weight.copy_(src["key_embedding.weight"])

    def _embed_modality(
        self,
        x: torch.Tensor,
        proj: nn.Linear,
        key_emb: Optional[nn.Embedding],
        vocab_size: int,
        mod_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project + add modality token + positional encoding for one stream.

        Returns ``(embedded, pad_mask)`` where ``pad_mask`` is True for
        padded (all-zero) positions that must be excluded from attention
        and from the masked mean pool.
        """
        pad_mask = ~x.any(dim=-1)
        if vocab_size > 0 and key_emb is not None:
            timing = x[..., :-1]
            cat_ids = x[..., -1].long().clamp(0, vocab_size - 1)
            e = proj(timing) + key_emb(cat_ids)
        else:
            e = proj(x)
        mod_token = self.modality_emb(
            torch.full((1,), mod_id, dtype=torch.long, device=e.device)
        )
        e = e + mod_token
        e = self.positional_encoding(e)
        return e, pad_mask

    def forward(
        self,
        ks_x: torch.Tensor,
        touch_x: torch.Tensor,
        accel_x: torch.Tensor,
        gyro_x: torch.Tensor,
    ) -> torch.Tensor:
        """Encode one paired (ks, touch, accel, gyro) batch.

        Args:
            ks_x:    (B, L_ks, F_ks)
            touch_x: (B, L_touch, F_touch)
            accel_x: (B, L_accel, F_accel)
            gyro_x:  (B, L_gyro, F_gyro)

        Returns:
            (B, embedding_dim) L2-normalised embedding.
        """
        ks_e, ks_pad = self._embed_modality(
            ks_x, self.ks_proj, self.ks_key_emb, self.ks_vocab_size, _MOD_KS,
        )
        touch_e, touch_pad = self._embed_modality(
            touch_x, self.touch_proj, self.touch_key_emb,
            self.touch_vocab_size, _MOD_TOUCH,
        )
        accel_e, accel_pad = self._embed_modality(
            accel_x, self.accel_proj, self.accel_key_emb,
            self.accel_vocab_size, _MOD_ACCEL,
        )
        gyro_e, gyro_pad = self._embed_modality(
            gyro_x, self.gyro_proj, self.gyro_key_emb,
            self.gyro_vocab_size, _MOD_GYRO,
        )

        combined = torch.cat([ks_e, touch_e, accel_e, gyro_e], dim=1)
        combined_pad = torch.cat([ks_pad, touch_pad, accel_pad, gyro_pad], dim=1)

        # Defensive guard: if a sample is entirely padding across all
        # modalities (e.g. the loader returned 0 events everywhere) we
        # would divide by zero in the masked mean. clamp(min=1) below
        # protects the divisor, but we also need to ensure
        # src_key_padding_mask does not mask out every position -- the
        # Transformer kernel can NaN when an entire row is masked. Mark
        # the first position as valid in that pathological case.
        all_masked = combined_pad.all(dim=1)
        if all_masked.any():
            combined_pad = combined_pad.clone()
            combined_pad[all_masked, 0] = False

        out = self.transformer(combined, src_key_padding_mask=combined_pad)

        valid = (~combined_pad).unsqueeze(-1).to(out.dtype)
        pooled = (out * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)

        emb = self.fc(pooled)
        emb = nn.functional.normalize(emb, p=2, dim=1)
        return emb
