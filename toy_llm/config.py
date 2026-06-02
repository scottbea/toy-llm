"""Model and training hyper-parameters.

Everything tunable about the toy model lives in :class:`Config`. Adjust a field
and re-run -- the whole demo trains in seconds on a CPU.
"""

from dataclasses import dataclass


@dataclass
class Config:
    """Hyper-parameters for :class:`toy_llm.model.TinyLLM` and training.

    ``vocab_size`` must match the length of the vocabulary the model is built
    with; :class:`toy_llm.model.TinyLLM` validates this at construction time.
    """

    vocab_size: int = 68
    block_size: int = 8          # max context length
    n_embd: int = 64             # embedding width
    n_blocks: int = 4            # number of transformer blocks
    dropout: float = 0.0
    batch_size: int = 16
    max_iters: int = 3600
    learning_rate: float = 3e-3
    seed: int = 42
