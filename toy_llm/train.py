"""Training loop for the toy model."""

import random
from typing import Optional

import torch

from toy_llm.config import Config
from toy_llm.data import build_token_stream, get_batch
from toy_llm.model import TinyLLM
from toy_llm.vocab import DEFAULT_VOCAB, Vocab


def resolve_device() -> torch.device:
    """Pick CUDA if available, otherwise CPU. A GPU is not required."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_model(
    cfg: Optional[Config] = None,
    vocab: Vocab = DEFAULT_VOCAB,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> TinyLLM:
    """Train a :class:`TinyLLM` from scratch and return it.

    Args:
        cfg: hyper-parameters; a default :class:`Config` is used if omitted.
        vocab: vocabulary to build the model and corpus with.
        device: target device; auto-selected if omitted.
        verbose: when True, print device info and periodic loss values.
    """
    if cfg is None:
        cfg = Config()

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    # Makes the CPU demo snappy and deterministic-ish on many laptops.
    torch.set_num_threads(1)

    if device is None:
        device = resolve_device()

    data = build_token_stream(vocab)
    model = TinyLLM(cfg, vocab).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=1e-4,
    )

    if verbose:
        print(f"Device: {device}")
        print(f"Vocab size: {cfg.vocab_size}")
        print(f"Embedding width: {cfg.n_embd}")
        print(f"Blocks: {cfg.n_blocks}")
        print(f"Block size/context length: {cfg.block_size}")
        print()

    model.train()

    for step in range(cfg.max_iters):
        xb, yb = get_batch(data, cfg, device)

        logits, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if verbose and (step % 100 == 0 or step == cfg.max_iters - 1):
            print(f"step {step:4d} | loss {loss.item():.4f}")

    if verbose:
        print()

    return model
