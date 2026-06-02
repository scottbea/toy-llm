"""Saving and loading trained model weights.

A checkpoint bundles everything needed to rebuild the exact model: the weights
(``state_dict``), the :class:`~toy_llm.config.Config`, and the vocabulary words.
That means loading does not depend on the defaults still matching what was
trained -- the checkpoint is self-describing.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Optional, Union

import torch

from toy_llm.config import Config
from toy_llm.model import TinyLLM
from toy_llm.vocab import Vocab

# Bump if the on-disk payload layout ever changes.
CHECKPOINT_VERSION = 1

# Default location for the CLI, relative to the current working directory.
DEFAULT_CHECKPOINT_PATH = "toy-llm.pt"

PathLike = Union[str, Path]


def save_checkpoint(model: TinyLLM, path: PathLike = DEFAULT_CHECKPOINT_PATH) -> Path:
    """Persist a model's weights, config, and vocabulary to ``path``.

    Returns the resolved :class:`~pathlib.Path` written to.
    """
    path = Path(path)
    payload = {
        "version": CHECKPOINT_VERSION,
        "config": asdict(model.cfg),
        "vocab": list(model.vocab.words),
        "state_dict": model.state_dict(),
    }
    torch.save(payload, path)
    return path


def load_checkpoint(
    path: PathLike = DEFAULT_CHECKPOINT_PATH,
    device: Optional[torch.device] = None,
) -> TinyLLM:
    """Rebuild a :class:`TinyLLM` from a checkpoint and load its weights.

    The returned model is in eval mode and moved to ``device`` (CPU if omitted).

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        ValueError: if the checkpoint version is not understood.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint found at {path}")

    map_location = device if device is not None else torch.device("cpu")
    payload = torch.load(path, map_location=map_location, weights_only=True)

    version = payload.get("version")
    if version != CHECKPOINT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint version {version!r}; "
            f"this build expects {CHECKPOINT_VERSION}."
        )

    cfg = Config(**payload["config"])
    vocab = Vocab(payload["vocab"])

    model = TinyLLM(cfg, vocab)
    model.load_state_dict(payload["state_dict"])
    model.to(map_location)
    model.eval()
    return model
