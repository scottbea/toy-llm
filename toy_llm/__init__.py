"""toy-llm: a trivial, from-scratch educational decoder-only LLM.

The package is intentionally small enough to read end to end. The public API
re-exports the handful of pieces most demos and tests reach for.
"""

from toy_llm.checkpoint import (
    DEFAULT_CHECKPOINT_PATH,
    load_checkpoint,
    save_checkpoint,
)
from toy_llm.config import Config
from toy_llm.data import CORPUS_LINES, build_token_stream, get_batch
from toy_llm.model import (
    FeedForward,
    SingleHeadSelfAttention,
    TinyLLM,
    TransformerBlock,
)
from toy_llm.vocab import DEFAULT_VOCAB, VOCAB_WORDS, Vocab

__version__ = "0.2.0"

__all__ = [
    "Config",
    "Vocab",
    "VOCAB_WORDS",
    "DEFAULT_VOCAB",
    "CORPUS_LINES",
    "build_token_stream",
    "get_batch",
    "save_checkpoint",
    "load_checkpoint",
    "DEFAULT_CHECKPOINT_PATH",
    "SingleHeadSelfAttention",
    "FeedForward",
    "TransformerBlock",
    "TinyLLM",
    "__version__",
]
