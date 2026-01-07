"""Pytest configuration and fixtures for PWS-DVC tests."""
import pytest
import torch
import numpy as np
import random


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@pytest.fixture(scope="session", autouse=True)
def setup_seed():
    """Set seed before all tests."""
    set_seed(42)


@pytest.fixture
def device():
    """Get device for testing."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def sample_video_features():
    """Create sample video features for testing.
    
    Returns:
        Tensor of shape (batch=2, seq_len=100, feature_dim=4096)
    """
    return torch.randn(2, 100, 4096)


@pytest.fixture
def sample_captions():
    """Create sample caption token ids for testing.
    
    Returns:
        Tensor of shape (batch=2, caption_len=20)
    """
    return torch.randint(0, 10000, (2, 20))


@pytest.fixture
def sample_events():
    """Create sample event specifications for testing.
    
    Returns:
        Tensor of shape (batch=2, 2) with (center, width) in [0, 1]
    """
    centers = torch.rand(2, 1)
    widths = torch.rand(2, 1) * 0.5 + 0.1  # Width between 0.1 and 0.6
    return torch.cat([centers, widths], dim=1)


@pytest.fixture
def model_config():
    """Default model configuration for testing."""
    return {
        "d_model": 512,
        "nhead": 8,
        "num_encoder_layers": 2,  # Reduced for faster testing
        "num_decoder_layers": 2,
        "dim_feedforward": 1024,
        "dropout": 0.1,
        "vocab_size": 10000,
        "max_video_len": 100,
        "max_caption_len": 30,
        "num_anchors": 15,
        "feature_dim": 4096,
        "pad_token_id": 0,
        "bos_token_id": 2,
        "eos_token_id": 3,
    }
