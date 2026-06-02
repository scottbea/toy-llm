import torch

from toy_llm import Config
from toy_llm.data import CORPUS_LINES, build_token_stream, get_batch
from toy_llm.vocab import DEFAULT_VOCAB


def test_every_corpus_word_is_in_vocab():
    # encode() raises on unknown tokens, so this asserts coverage.
    for line in CORPUS_LINES:
        DEFAULT_VOCAB.encode(line)


def test_build_token_stream_length():
    expected_per_pass = sum(len(DEFAULT_VOCAB.encode(line)) for line in CORPUS_LINES)
    stream = build_token_stream(repeats=3)
    assert stream.dtype == torch.long
    assert stream.ndim == 1
    assert len(stream) == expected_per_pass * 3


def test_get_batch_shapes():
    cfg = Config(block_size=4, batch_size=8)
    data = build_token_stream(repeats=5)
    x, y = get_batch(data, cfg, torch.device("cpu"))
    assert x.shape == (cfg.batch_size, cfg.block_size)
    assert y.shape == (cfg.batch_size, cfg.block_size)


def test_get_batch_targets_are_inputs_shifted_by_one():
    cfg = Config(block_size=4, batch_size=8)
    data = build_token_stream(repeats=5)
    gen = torch.Generator().manual_seed(123)
    x, y = get_batch(data, cfg, torch.device("cpu"), generator=gen)
    # y[:, :-1] should equal x[:, 1:]: both are "the next token".
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_get_batch_is_deterministic_with_generator():
    cfg = Config(block_size=4, batch_size=8)
    data = build_token_stream(repeats=5)
    x1, y1 = get_batch(data, cfg, torch.device("cpu"), generator=torch.Generator().manual_seed(7))
    x2, y2 = get_batch(data, cfg, torch.device("cpu"), generator=torch.Generator().manual_seed(7))
    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)
