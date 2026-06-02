"""The synthetic word-level vocabulary and tokenizer.

This toy model uses the simplest possible tokenizer: one token per whitespace
separated word, drawn from a fixed, all-uppercase vocabulary. Real models use
sub-word tokenization, but word-level keeps the mechanics easy to follow.
"""

from typing import Iterable, List

# A synthetic 68-word, "Dick-and-Jane"-style early-reader vocabulary.
# This is synthetic early-reader-style text, not the original copyrighted books.
VOCAB_WORDS: List[str] = [
    "A", "AND", "AWAY", "BABY", "BALL", "BIG", "BLUE", "BOAT", "BOOK", "BOY",
    "CAN", "CAT", "COME", "DAY", "DICK", "DOG", "DOWN", "FATHER", "FIND", "FOR",
    "FUN", "GET", "GO", "GOOD", "GREEN", "HAS", "HERE", "HOUSE", "IN", "IS",
    "IT", "JANE", "JUMP", "LIKE", "LITTLE", "LOOK", "MAKE", "ME", "MOTHER", "MY",
    "NOT", "OH", "ON", "ONE", "PLAY", "PUFF", "RED", "RIDE", "RUN", "SAID",
    "SALLY", "SEE", "SPOT", "THE", "THIS", "THREE", "TO", "TOY", "TWO", "UP",
    "WANT", "WE", "WILL", "WITH", "WORK", "YELLOW", "YOU", "YOUR",
]


class Vocab:
    """A fixed word-level vocabulary with encode/decode helpers.

    Tokens are case-insensitive on the way in (text is upper-cased) and emitted
    upper-cased on the way out.
    """

    def __init__(self, words: Iterable[str]):
        self.words: List[str] = list(words)
        self.stoi = {word: i for i, word in enumerate(self.words)}
        self.itos = {i: word for word, i in self.stoi.items()}

    def __len__(self) -> int:
        return len(self.words)

    def encode(self, text: str) -> List[int]:
        """Convert word text into token ids.

        Raises:
            ValueError: if any word is not in the vocabulary.
        """
        words = text.upper().split()
        unknown = [w for w in words if w not in self.stoi]
        if unknown:
            raise ValueError(
                f"Unknown token(s): {unknown}. Add them to the vocabulary first."
            )
        return [self.stoi[w] for w in words]

    def decode(self, ids: Iterable[int]) -> str:
        """Convert token ids back into uppercase word text."""
        return " ".join(self.itos[int(i)] for i in ids)


    def __iter__(self):
        """Allow iterating over the vocabulary words directly."""
        return iter(self.words)

# A ready-to-use default instance built from the synthetic vocabulary above.
DEFAULT_VOCAB = Vocab(VOCAB_WORDS)
