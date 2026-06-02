import pytest
import torch

from toy_llm import Config, TinyLLM
from toy_llm.model import SingleHeadSelfAttention, TransformerBlock
from toy_llm.vocab import DEFAULT_VOCAB, Vocab


def test_construction_rejects_vocab_size_mismatch():
    cfg = Config(vocab_size=5)  # does not match the 68-word default vocab
    with pytest.raises(ValueError, match="vocab_size"):
        TinyLLM(cfg, DEFAULT_VOCAB)


def test_forward_logits_shape(untrained_model, tiny_cfg):
    idx = torch.randint(0, tiny_cfg.vocab_size, (3, tiny_cfg.block_size))
    logits, loss = untrained_model(idx)
    assert logits.shape == (3, tiny_cfg.block_size, tiny_cfg.vocab_size)
    assert loss is None


def test_forward_with_targets_returns_scalar_loss(untrained_model, tiny_cfg):
    idx = torch.randint(0, tiny_cfg.vocab_size, (3, tiny_cfg.block_size))
    targets = torch.randint(0, tiny_cfg.vocab_size, (3, tiny_cfg.block_size))
    logits, loss = untrained_model(idx, targets)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_forward_rejects_sequence_longer_than_block_size(untrained_model, tiny_cfg):
    idx = torch.randint(0, tiny_cfg.vocab_size, (1, tiny_cfg.block_size + 1))
    with pytest.raises(ValueError, match="exceeds block size"):
        untrained_model(idx)


def test_attention_is_causal():
    # Each row of the attention matrix must sum to 1 and place zero weight on
    # future positions (upper triangle).
    torch.manual_seed(0)
    attn = SingleHeadSelfAttention(n_embd=16, block_size=8, dropout=0.0)
    x = torch.randn(2, 6, 16)
    _, weights = attn(x, return_weights=True)
    assert weights.shape == (2, 6, 6)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 6), atol=1e-5)
    for i in range(6):
        for j in range(i + 1, 6):
            assert torch.all(weights[:, i, j] == 0)


def test_transformer_block_is_shape_preserving():
    torch.manual_seed(0)
    block = TransformerBlock(n_embd=16, block_size=8, dropout=0.0)
    x = torch.randn(2, 5, 16)
    assert block(x).shape == x.shape


def test_next_token_probs_returns_top_k_distribution(untrained_model):
    results = untrained_model.next_token_probs("SEE SPOT", top_k=5)
    assert len(results) == 5
    words, probs = zip(*results)
    assert all(w in DEFAULT_VOCAB.stoi for w in words)
    # topk is sorted descending.
    assert list(probs) == sorted(probs, reverse=True)
    assert all(0.0 <= p <= 1.0 for p in probs)


def test_generate_appends_requested_tokens(untrained_model):
    out = untrained_model.generate("SEE SPOT", max_new_tokens=3, sample=False)
    words = out.split()
    assert words[:2] == ["SEE", "SPOT"]
    assert len(words) == 2 + 3


def test_generate_greedy_is_deterministic(untrained_model):
    a = untrained_model.generate("SEE SPOT", max_new_tokens=4, sample=False)
    b = untrained_model.generate("SEE SPOT", max_new_tokens=4, sample=False)
    assert a == b


def test_generate_handles_prompt_longer_than_block_size(untrained_model, tiny_cfg):
    long_prompt = "SEE SPOT RUN SEE SPOT JUMP"  # 6 words > block_size (4)
    out = untrained_model.generate(long_prompt, max_new_tokens=2, sample=False)
    assert len(out.split()) == len(long_prompt.split()) + 2


def test_first_block_attention_matrix_shape(untrained_model):
    words, weights = untrained_model.first_block_attention_matrix("SEE SPOT RUN")
    assert words == ["SEE", "SPOT", "RUN"]
    assert weights.shape == (3, 3)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(3), atol=1e-5)


def test_model_runs_with_custom_vocab():
    words = ["A", "B", "C", "D"]
    vocab = Vocab(words)
    cfg = Config(vocab_size=len(vocab), block_size=4, n_embd=8, n_blocks=1)
    model = TinyLLM(cfg, vocab)
    out = model.generate("A B", max_new_tokens=2, sample=False)
    assert all(w in words for w in out.split())
