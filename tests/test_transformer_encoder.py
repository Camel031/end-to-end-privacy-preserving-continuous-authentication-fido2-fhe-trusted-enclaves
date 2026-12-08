import torch
import pytest


def test_model_output_shape(config: dict):
    from src.model.transformer_encoder import TransformerBiEncoder

    model_cfg = config["model"]
    model = TransformerBiEncoder(
        num_features=config["data"]["num_features"],
        d_model=model_cfg["d_model"],
        n_heads=model_cfg["n_heads"],
        n_layers=model_cfg["n_layers"],
        d_ff=model_cfg["d_ff"],
        dropout=model_cfg["dropout"],
        embedding_dim=model_cfg["embedding_dim"],
    )

    x = torch.rand(8, 50, 5)
    embedding = model(x)

    assert embedding.shape == (8, 128)


def test_embedding_is_l2_normalized(config: dict):
    from src.model.transformer_encoder import TransformerBiEncoder

    model_cfg = config["model"]
    model = TransformerBiEncoder(
        num_features=config["data"]["num_features"],
        d_model=model_cfg["d_model"],
        n_heads=model_cfg["n_heads"],
        n_layers=model_cfg["n_layers"],
        d_ff=model_cfg["d_ff"],
        dropout=model_cfg["dropout"],
        embedding_dim=model_cfg["embedding_dim"],
    )

    x = torch.rand(4, 50, 5)
    embedding = model(x)

    norms = torch.norm(embedding, dim=1)
    torch.testing.assert_close(norms, torch.ones(4), atol=1e-5, rtol=1e-5)


def test_shared_weights():
    """Bi-encoder uses shared weights: same input -> same output."""
    from src.model.transformer_encoder import TransformerBiEncoder

    model = TransformerBiEncoder(
        num_features=5, d_model=64, n_heads=4, n_layers=2,
        d_ff=128, dropout=0.0, embedding_dim=32,
    )
    model.eval()

    x = torch.rand(2, 10, 5)
    e1 = model(x)
    e2 = model(x)

    torch.testing.assert_close(e1, e2)


def test_padding_invariance():
    """Output should be (essentially) the same regardless of how much zero
    padding follows the real keystrokes — padded positions must not bleed
    into self-attention or the mean pool."""
    from src.model.transformer_encoder import TransformerBiEncoder

    torch.manual_seed(0)
    model = TransformerBiEncoder(
        num_features=5, d_model=64, n_heads=4, n_layers=2,
        d_ff=128, dropout=0.0, embedding_dim=32,
    )
    model.eval()

    real = torch.rand(2, 11, 5) + 0.1  # all positions strictly non-zero
    short = real
    long = torch.zeros(2, 50, 5)
    long[:, :11, :] = real

    out_short = model(short)
    out_long = model(long)

    torch.testing.assert_close(out_short, out_long, atol=1e-5, rtol=1e-5)


def test_padding_treated_as_padding():
    """A row of all zeros at position k must be flagged as padding by the
    model (i.e. not contribute to the embedding)."""
    from src.model.transformer_encoder import TransformerBiEncoder

    torch.manual_seed(0)
    model = TransformerBiEncoder(
        num_features=5, d_model=64, n_heads=4, n_layers=2,
        d_ff=128, dropout=0.0, embedding_dim=32,
    )
    model.eval()

    seq = torch.rand(1, 16, 5) + 0.1
    seq_with_zeros = seq.clone()
    seq_with_zeros[:, 11:, :] = 0.0  # last 5 positions become padding

    seq_truncated = seq[:, :11, :]

    out_with_zeros = model(seq_with_zeros)
    out_truncated = model(seq_truncated)

    torch.testing.assert_close(out_with_zeros, out_truncated, atol=1e-5, rtol=1e-5)


def test_model_parameter_count():
    from src.model.transformer_encoder import TransformerBiEncoder

    model = TransformerBiEncoder(
        num_features=5, d_model=256, n_heads=8, n_layers=6,
        d_ff=512, dropout=0.1, embedding_dim=128,
    )

    total_params = sum(p.numel() for p in model.parameters())
    assert 1_500_000 < total_params < 4_000_000, f"Got {total_params} params"
