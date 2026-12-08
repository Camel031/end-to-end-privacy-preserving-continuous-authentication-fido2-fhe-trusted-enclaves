import torch
import numpy as np
import pytest


def test_trainer_one_epoch():
    from src.model.transformer_encoder import TransformerBiEncoder
    from src.model.trainer import Trainer

    model = TransformerBiEncoder(
        num_features=5, d_model=32, n_heads=4, n_layers=1,
        d_ff=64, dropout=0.0, embedding_dim=16,
    )

    sessions = {
        f"u{i}": [np.random.randn(10, 5).astype(np.float32) for _ in range(10)]
        for i in range(4)
    }

    trainer = Trainer(
        model=model,
        sessions=sessions,
        sequence_length=10,
        batch_size=8,
        learning_rate=0.001,
        triplet_margin=1.0,
        device="cpu",
    )

    loss_before = trainer.evaluate()
    trainer.train_one_epoch()
    loss_after = trainer.evaluate()

    assert isinstance(loss_after, float)
    assert loss_after >= 0


def test_trainer_with_val_sessions_uses_val_loader():
    from src.model.transformer_encoder import TransformerBiEncoder
    from src.model.trainer import Trainer

    model = TransformerBiEncoder(
        num_features=5, d_model=32, n_heads=4, n_layers=1,
        d_ff=64, dropout=0.0, embedding_dim=16,
    )
    train_sessions = {
        f"u{i}": [np.random.randn(10, 5).astype(np.float32) for _ in range(8)]
        for i in range(4)
    }
    val_sessions = {
        f"v{i}": [np.random.randn(10, 5).astype(np.float32) for _ in range(6)]
        for i in range(3)
    }
    trainer = Trainer(
        model=model, sessions=train_sessions, val_sessions=val_sessions,
        sequence_length=10, batch_size=4, learning_rate=0.001,
        triplet_margin=1.0, device="cpu", mining="batch_semi_hard",
    )
    assert trainer.val_dataloader is not None
    val_loss = trainer.evaluate()
    assert isinstance(val_loss, float)
    assert val_loss >= 0


def test_trainer_rejects_unknown_mining():
    from src.model.transformer_encoder import TransformerBiEncoder
    from src.model.trainer import Trainer

    model = TransformerBiEncoder(
        num_features=5, d_model=16, n_heads=2, n_layers=1,
        d_ff=32, dropout=0.0, embedding_dim=8,
    )
    sessions = {
        f"u{i}": [np.random.randn(10, 5).astype(np.float32) for _ in range(5)]
        for i in range(3)
    }
    with pytest.raises(ValueError):
        Trainer(
            model=model, sessions=sessions, sequence_length=10,
            batch_size=4, learning_rate=0.001, triplet_margin=1.0,
            device="cpu", mining="bogus",
        )


def test_mining_warmup_switch():
    """Trainer should use warmup_mining for epochs 1..warmup_epochs and the
    main mining strategy from epoch warmup_epochs+1 onward."""
    from src.model.transformer_encoder import TransformerBiEncoder
    from src.model.trainer import Trainer

    model = TransformerBiEncoder(
        num_features=5, d_model=16, n_heads=2, n_layers=1,
        d_ff=32, dropout=0.0, embedding_dim=8,
    )
    sessions = {
        f"u{i}": [np.random.randn(10, 5).astype(np.float32) for _ in range(5)]
        for i in range(3)
    }
    trainer = Trainer(
        model=model, sessions=sessions, sequence_length=10,
        batch_size=4, learning_rate=0.001, triplet_margin=1.0, device="cpu",
        mining="batch_hard", warmup_epochs=3, warmup_mining="batch_all",
    )
    assert trainer._mining_for_epoch(1) == "batch_all"
    assert trainer._mining_for_epoch(3) == "batch_all"
    assert trainer._mining_for_epoch(4) == "batch_hard"
    assert trainer._mining_for_epoch(100) == "batch_hard"


def test_trainer_rejects_unknown_warmup_mining():
    from src.model.transformer_encoder import TransformerBiEncoder
    from src.model.trainer import Trainer

    model = TransformerBiEncoder(
        num_features=5, d_model=16, n_heads=2, n_layers=1,
        d_ff=32, dropout=0.0, embedding_dim=8,
    )
    sessions = {
        f"u{i}": [np.random.randn(10, 5).astype(np.float32) for _ in range(5)]
        for i in range(3)
    }
    with pytest.raises(ValueError):
        Trainer(
            model=model, sessions=sessions, sequence_length=10,
            batch_size=4, learning_rate=0.001, triplet_margin=1.0,
            device="cpu", mining="batch_hard",
            warmup_epochs=5, warmup_mining="not_a_strategy",
        )


def test_trainer_save_load_checkpoint(tmp_path):
    from src.model.transformer_encoder import TransformerBiEncoder
    from src.model.trainer import Trainer

    model = TransformerBiEncoder(
        num_features=5, d_model=32, n_heads=4, n_layers=1,
        d_ff=64, dropout=0.0, embedding_dim=16,
    )

    sessions = {
        f"u{i}": [np.random.randn(10, 5).astype(np.float32) for _ in range(5)]
        for i in range(3)
    }

    trainer = Trainer(
        model=model, sessions=sessions, sequence_length=10,
        batch_size=4, learning_rate=0.001, triplet_margin=1.0, device="cpu",
    )

    ckpt_path = tmp_path / "checkpoint.pt"
    trainer.save_checkpoint(ckpt_path)
    assert ckpt_path.exists()

    trainer.load_checkpoint(ckpt_path)
