"""Joint cross-modal Transformer for paired keystroke + mouse sessions.

Single Transformer that ingests both modalities in one self-attention
stack. Each modality gets its own input projection (timing dims +
categorical embedding) and a learned modality token. The combined
sequence flows through a stack of standard Transformer encoder
layers, so attention is free to mix keystroke and mouse positions
when that helps user identification.

Why this should beat late fusion:

  - Late fusion (`d = w_k * d_keystroke + w_m * d_mouse`) treats the
    two modalities as independent observations. It cannot learn that
    "user A pauses on the mouse 200 ms before pressing digit 4" or
    similar cross-modal signatures.
  - The joint model sees both event streams at once and can pick up
    such signatures via cross-modal attention.

Input shape:

    ks_x : (batch, ks_seq_len, ks_num_features)
        ks_num_features = 5 (Aalto/KMT keystroke schema)
        last column = key_id (integer in [0, ks_vocab_size))
    ms_x : (batch, ms_seq_len, ms_num_features)
        ms_num_features = 7 (Sapimouse/KMT mouse schema)
        last column = button_state_id (integer in [0, ms_vocab_size))

Output:

    embedding : (batch, embedding_dim), L2-normalised. The same
    contrastive losses (SupCon, triplet_*) the rest of the codebase
    uses apply unchanged.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn

from src.model.transformer_encoder import SinusoidalPositionalEncoding


class JointKMTEncoder(nn.Module):
    """Cross-modal joint encoder.

    Args:
        ks_num_features: 5 for our keystroke schema.
        ks_vocab_size:   78 for KMT, 95 for Aalto, 0 to disable.
        ms_num_features: 7 for our mouse schema.
        ms_vocab_size:   8 for mouse (0 reserved for padding).
        d_model:         dimensionality of the joint Transformer hidden state.
        n_heads:         attention heads.
        n_layers:        TransformerEncoderLayers in the joint stack.
        d_ff:            feed-forward dim.
        dropout:         attention/FFN dropout.
        embedding_dim:   output L2-normalised embedding dim.
    """

    def __init__(
        self,
        ks_num_features: int,
        ks_vocab_size: int,
        ms_num_features: int,
        ms_vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        dropout: float,
        embedding_dim: int,
    ) -> None:
        super().__init__()
        self.ks_vocab_size = ks_vocab_size
        self.ms_vocab_size = ms_vocab_size

        # Keystroke projection. If the keystroke has a key-id column we
        # split it off into an embedding (same trick as the single-modality
        # TransformerBiEncoder).
        if ks_vocab_size > 0:
            self.ks_proj = nn.Linear(ks_num_features - 1, d_model)
            self.ks_key_emb = nn.Embedding(ks_vocab_size, d_model)
            nn.init.normal_(self.ks_key_emb.weight, mean=0.0, std=0.1)
        else:
            self.ks_proj = nn.Linear(ks_num_features, d_model)

        if ms_vocab_size > 0:
            self.ms_proj = nn.Linear(ms_num_features - 1, d_model)
            self.ms_btn_emb = nn.Embedding(ms_vocab_size, d_model)
            nn.init.normal_(self.ms_btn_emb.weight, mean=0.0, std=0.1)
        else:
            self.ms_proj = nn.Linear(ms_num_features, d_model)

        # Modality token, added (not concatenated) to every position so
        # the Transformer always knows which modality each slot is from.
        self.modality_emb = nn.Embedding(2, d_model)
        nn.init.normal_(self.modality_emb.weight, mean=0.0, std=0.1)

        # Sinusoidal positional encoding shared across modalities --
        # the model has the modality token to disambiguate, and using
        # the same PE lets it learn cross-modal temporal alignment
        # naturally (e.g. position 5 of the keystroke stream attends
        # to position 5 of the mouse stream when timing matters).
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
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.fc = nn.Linear(d_model, embedding_dim)

    def load_modality_pretrains(
        self,
        ks_checkpoint: Path | str | None,
        ms_checkpoint: Path | str | None,
        device: str = "cpu",
    ) -> None:
        """Init the per-modality projections from single-modality checkpoints.

        Loads the ``feature_projection`` and (if present) ``key_embedding``
        weights from a TransformerBiEncoder checkpoint into the
        corresponding modality stream of this joint encoder. The
        Transformer stack, modality token, and final FC are left at
        their random init -- those layers need to learn the
        cross-modal mixing the single-modality models never saw.

        Why this matters: from-scratch joint training failed on KMT
        because 620 paired samples were too few to learn both
        modality-specific features AND cross-modal attention. With
        the projections initialised, only the cross-modal layers
        need new gradient.
        """
        if ks_checkpoint is not None:
            state = torch.load(ks_checkpoint, map_location=device, weights_only=True)
            src = state["model_state_dict"]
            with torch.no_grad():
                self.ks_proj.weight.copy_(src["feature_projection.weight"])
                self.ks_proj.bias.copy_(src["feature_projection.bias"])
                if self.ks_vocab_size > 0 and "key_embedding.weight" in src:
                    self.ks_key_emb.weight.copy_(src["key_embedding.weight"])

        if ms_checkpoint is not None:
            state = torch.load(ms_checkpoint, map_location=device, weights_only=True)
            src = state["model_state_dict"]
            with torch.no_grad():
                self.ms_proj.weight.copy_(src["feature_projection.weight"])
                self.ms_proj.bias.copy_(src["feature_projection.bias"])
                if self.ms_vocab_size > 0 and "key_embedding.weight" in src:
                    self.ms_btn_emb.weight.copy_(src["key_embedding.weight"])

    def forward(self, ks_x: torch.Tensor, ms_x: torch.Tensor) -> torch.Tensor:
        """Encode one paired (keystroke, mouse) batch.

        Args:
            ks_x: (B, L_k, F_k)
            ms_x: (B, L_m, F_m)
        Returns:
            (B, embedding_dim) L2-normalised.
        """
        b = ks_x.size(0)
        ks_pad = ~ks_x.any(dim=-1)
        ms_pad = ~ms_x.any(dim=-1)

        if self.ks_vocab_size > 0:
            ks_timing = ks_x[..., :-1]
            ks_keys = ks_x[..., -1].long().clamp(0, self.ks_vocab_size - 1)
            ks_e = self.ks_proj(ks_timing) + self.ks_key_emb(ks_keys)
        else:
            ks_e = self.ks_proj(ks_x)

        if self.ms_vocab_size > 0:
            ms_timing = ms_x[..., :-1]
            ms_btn = ms_x[..., -1].long().clamp(0, self.ms_vocab_size - 1)
            ms_e = self.ms_proj(ms_timing) + self.ms_btn_emb(ms_btn)
        else:
            ms_e = self.ms_proj(ms_x)

        device = ks_e.device
        ks_e = ks_e + self.modality_emb(torch.zeros(1, dtype=torch.long, device=device))
        ms_e = ms_e + self.modality_emb(torch.ones(1, dtype=torch.long, device=device))

        ks_e = self.positional_encoding(ks_e)
        ms_e = self.positional_encoding(ms_e)

        combined = torch.cat([ks_e, ms_e], dim=1)
        combined_pad = torch.cat([ks_pad, ms_pad], dim=1)

        out = self.transformer(combined, src_key_padding_mask=combined_pad)

        # Masked mean pool over real positions only.
        valid = (~combined_pad).unsqueeze(-1).to(out.dtype)
        pooled = (out * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)

        emb = self.fc(pooled)
        emb = nn.functional.normalize(emb, p=2, dim=1)
        return emb
