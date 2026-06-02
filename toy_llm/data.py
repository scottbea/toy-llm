"""The synthetic training corpus and batch creation.

The corpus is a small list of early-reader-style sentences. We flatten them
into one long stream of token ids and draw random fixed-length windows from it
during training. This deliberately ignores sentence boundaries -- fine for
showing mechanics, though real models use richer data pipelines.
"""

from typing import List, Optional, Tuple

import torch

from toy_llm.config import Config
from toy_llm.vocab import DEFAULT_VOCAB, Vocab

CORPUS_LINES: List[str] = [
    "SEE SPOT RUN",
    "SEE SPOT JUMP",
    "SEE SPOT PLAY",
    "SEE SPOT GO",

    "SEE JANE RUN",
    "SEE DICK RUN",
    "SEE SALLY PLAY",
    "SEE PUFF JUMP",

    "SPOT CAN RUN",
    "SPOT CAN JUMP",
    "SPOT CAN PLAY",

    "THE DOG CAN RUN",
    "THE DOG WILL PLAY",
    "THE CAT CAN JUMP",

    "YOU WILL FIND SPOT",
    "YOU WILL FIND JANE",
    "YOU WILL FIND DICK",
    "YOU WILL FIND PUFF",

    "JANE WILL FIND SPOT",
    "DICK WILL FIND JANE",
    "SALLY WILL FIND PUFF",

    "JANE WILL PLAY WITH DICK",
    "SALLY WILL PLAY WITH JANE",

    "DICK AND JANE PLAY",
    "SALLY AND PUFF PLAY",
    "JANE AND DICK RUN",

    "THE BIG DOG CAN RUN",
    "THE LITTLE CAT CAN PLAY",

    "THE RED BALL IS HERE",
    "THE BLUE BOAT IS HERE",
    "THE GREEN BOOK IS HERE",

    "LOOK THE DOG",
    "COME HERE JANE",
    "COME HERE DICK",

    "GO DOWN TO THE HOUSE",
    "GO UP TO THE HOUSE",

    "FATHER AND MOTHER WORK",
    "WE LIKE FUN",
    "WE LIKE TO PLAY",

    "IT IS A GOOD DAY",
    "THIS IS MY TOY",
    "THIS IS YOUR TOY",

    "ONE TWO THREE",
    "GET THE BALL",
    "MAKE THE BOAT GO",
    "RIDE IN THE BOAT",

    "OH SEE THE BABY",
    "THE BABY HAS A TOY",
    "THE BOY HAS A BOOK",

    "THE BOOK IS YELLOW",
    "THE BALL IS RED",
    "THE BOAT IS BLUE",
    "THE CAT IS GREEN",

    "YOU WANT TO PLAY",
    "MAKE WORK FUN",
    "WORK FOR MOTHER",
    "GO AWAY",
    "NOT DOWN",

    "JANE SAID SEE ME",
    "SPOT IS ON THE BOAT",
    "PLAY WITH ME",
]


def build_token_stream(
    vocab: Vocab = DEFAULT_VOCAB,
    lines: Optional[List[str]] = None,
    repeats: int = 100,
) -> torch.Tensor:
    """Encode the corpus and repeat it into one long 1-D tensor of token ids.

    Args:
        vocab: vocabulary used to encode each line.
        lines: corpus lines; defaults to :data:`CORPUS_LINES`.
        repeats: how many times to concatenate the whole corpus.

    Returns:
        A 1-D ``torch.long`` tensor of token ids.

    Raises:
        ValueError: if any corpus word is missing from ``vocab``.
    """
    if lines is None:
        lines = CORPUS_LINES

    tokens: List[int] = []
    for _ in range(repeats):
        for line in lines:
            tokens.extend(vocab.encode(line))

    return torch.tensor(tokens, dtype=torch.long)


def get_batch(
    data: torch.Tensor,
    cfg: Config,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create one random training batch of input/target windows.

    ``x`` is a batch of ``block_size`` token windows; ``y`` is ``x`` shifted one
    token to the right (the next-token targets).

    Shapes:
        x: ``[batch_size, block_size]``
        y: ``[batch_size, block_size]``

    Args:
        generator: optional ``torch.Generator`` for deterministic sampling.
    """
    high = len(data) - cfg.block_size - 1
    ix = torch.randint(0, high, (cfg.batch_size,), generator=generator)
    x = torch.stack([data[i:i + cfg.block_size] for i in ix])
    y = torch.stack([data[i + 1:i + cfg.block_size + 1] for i in ix])
    return x.to(device), y.to(device)
