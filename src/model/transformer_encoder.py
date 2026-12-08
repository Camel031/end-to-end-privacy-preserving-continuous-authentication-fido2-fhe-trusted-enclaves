import math

import torch
import torch.nn as nn


class TransformerBiEncoder(nn.Module):
    """Transformer Bi-encoder for behavioral biometric embedding.

    Architecture (based on Stragapede et al. 2023/2025):
        Input [B, seq_len, num_features]
        -> Feature Projection (Linear -> d_model)
        -> Sinusoidal Positional Encoding
        -> N x Transformer Encoder Layers
        -> Mean Pooling over sequence dimension
        -> FC -> embedding_dim
        -> L2 Normalize

    The same encoder is used for both enrollment and live sequences
    (shared weights = Siamese / Bi-encoder).
    """

    def __init__(
        self,
        num_features: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        dropout: float,
        embedding_dim: int,
        key_vocab_size: int = 0,
    ) -> None:
        super().__init__()

        # When `key_vocab_size > 0` the last input feature is treated as
        # an integer key id (looked up via `nn.Embedding`) and only the
        # remaining `num_features - 1` columns are projected linearly.
        # The two are summed before positional encoding.
        self.key_vocab_size = key_vocab_size
        if key_vocab_size > 0:
            self.feature_projection = nn.Linear(num_features - 1, d_model)
            self.key_embedding = nn.Embedding(key_vocab_size, d_model)
            # Default nn.Embedding init is N(0, 1) which gives per-row L2
            # ~sqrt(d_model). That is several times larger than the Linear
            # projection of [0,1] timing inputs (~0.2 per element), so at
            # init the key signal completely swamps the timing signal and
            # the model burns 5+ epochs un-doing this imbalance. Shrink to
            # std=0.1 so the two streams are comparable from epoch 1.
            nn.init.normal_(self.key_embedding.weight, mean=0.0, std=0.1)
        else:
            self.feature_projection = nn.Linear(num_features, d_model)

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
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
        )

        self.fc = nn.Linear(d_model, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of keystroke sequences into L2-normalized embeddings.

        A position is treated as padding when all of its features are zero
        (matches `pad_or_truncate` which fills with np.zeros). Padded positions
        are excluded from self-attention via `src_key_padding_mask` and from
        the mean pool via masked averaging, so the output is invariant to how
        much zero padding follows the real keystrokes.

        Args:
            x: shape [batch_size, seq_len, num_features]

        Returns:
            embeddings: shape [batch_size, embedding_dim], L2-normalized
        """
        # True where the position is padding (all features = 0)
        is_padding = ~x.any(dim=-1)  # [B, L]

        if self.key_vocab_size > 0:
            timing = x[..., :-1]
            key_ids = x[..., -1].long().clamp(0, self.key_vocab_size - 1)
            x = self.feature_projection(timing) + self.key_embedding(key_ids)
        else:
            x = self.feature_projection(x)
        x = self.positional_encoding(x)
        x = self.transformer_encoder(x, src_key_padding_mask=is_padding)

        # Masked mean pool over the real positions
        valid = (~is_padding).unsqueeze(-1).to(x.dtype)  # [B, L, 1]
        x = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)

        x = self.fc(x)
        x = nn.functional.normalize(x, p=2, dim=1)
        return x


class SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al. 2017)."""

    def __init__(self, d_model: int, max_len: int = 500) -> None:
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input tensor."""
        return x + self.pe[:, : x.size(1), :]
