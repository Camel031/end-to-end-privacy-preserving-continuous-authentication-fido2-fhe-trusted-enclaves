import pytest
import yaml
from pathlib import Path


@pytest.fixture(scope="session")
def config() -> dict:
    config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


@pytest.fixture
def sample_keystroke_sequence():
    """A fake 50-keystroke sequence with 5 features each."""
    import torch
    torch.manual_seed(42)
    return torch.rand(50, 5)


@pytest.fixture
def sample_batch():
    """A batch of 8 keystroke sequences."""
    import torch
    torch.manual_seed(42)
    return torch.rand(8, 50, 5)
