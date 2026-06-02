import torch

from toy_llm import Config, TinyLLM
from toy_llm.data import build_token_stream, get_batch
from toy_llm.train import train_model
from toy_llm.vocab import DEFAULT_VOCAB


def test_train_model_returns_tinyllm():
    cfg = Config(vocab_size=len(DEFAULT_VOCAB), n_embd=16, n_blocks=1, max_iters=5)
    model = train_model(cfg, device=torch.device("cpu"), verbose=False)
    assert isinstance(model, TinyLLM)


def test_training_reduces_loss():
    cfg = Config(
        vocab_size=len(DEFAULT_VOCAB),
        block_size=8,
        n_embd=32,
        n_blocks=2,
        batch_size=16,
        max_iters=200,
    )
    model = train_model(cfg, device=torch.device("cpu"), verbose=False)

    # Loss on a held-out-ish batch should be well below the random-init baseline
    # of ln(vocab_size).
    data = build_token_stream(DEFAULT_VOCAB)
    gen = torch.Generator().manual_seed(0)
    xb, yb = get_batch(data, cfg, torch.device("cpu"), generator=gen)
    _, loss = model(xb, yb)

    random_baseline = torch.log(torch.tensor(float(cfg.vocab_size)))
    assert loss.item() < random_baseline.item()


def test_trained_model_predicts_corpus_continuation(trained_model):
    # "YOU WILL FIND" is always followed by a name in the corpus.
    out = trained_model.generate("YOU WILL FIND", max_new_tokens=1, sample=False)
    assert out.split()[-1] in {"SPOT", "JANE", "DICK", "PUFF"}
