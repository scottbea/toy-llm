"""Shared pytest fixtures.

Tests use a deliberately tiny :class:`Config` so the whole suite runs in a
fraction of a second, even when it trains a model from scratch.
"""

import pytest
import torch

from toy_llm import Config, TinyLLM
from toy_llm.train import train_model
from toy_llm.vocab import DEFAULT_VOCAB


@pytest.fixture
def tiny_cfg() -> Config:
    """A small config matched to the default 68-word vocabulary."""
    return Config(
        vocab_size=len(DEFAULT_VOCAB),
        block_size=4,
        n_embd=16,
        n_blocks=2,
        batch_size=8,
        max_iters=10,
    )


@pytest.fixture
def untrained_model(tiny_cfg: Config) -> TinyLLM:
    torch.manual_seed(0)
    return TinyLLM(tiny_cfg)


@pytest.fixture(scope="session")
def trained_model() -> TinyLLM:
    """A model trained for a few hundred steps; shared across the session.

    Big enough to learn the corpus well enough for behavioural assertions,
    small enough to stay fast.
    """
    cfg = Config(
        vocab_size=len(DEFAULT_VOCAB),
        block_size=8,
        n_embd=32,
        n_blocks=2,
        batch_size=16,
        max_iters=400,
    )
    return train_model(cfg, device=torch.device("cpu"), verbose=False)
