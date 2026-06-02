import pytest
import torch

from toy_llm import Config, TinyLLM
from toy_llm.checkpoint import load_checkpoint, save_checkpoint
from toy_llm.vocab import DEFAULT_VOCAB, Vocab


def test_save_creates_file(untrained_model, tmp_path):
    path = save_checkpoint(untrained_model, tmp_path / "ckpt.pt")
    assert path.exists()


def test_load_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "does-not-exist.pt")


def test_roundtrip_preserves_config_and_vocab(untrained_model, tmp_path):
    save_checkpoint(untrained_model, tmp_path / "ckpt.pt")
    loaded = load_checkpoint(tmp_path / "ckpt.pt")
    assert loaded.cfg == untrained_model.cfg
    assert loaded.vocab.words == untrained_model.vocab.words


def test_roundtrip_preserves_weights(untrained_model, tmp_path):
    save_checkpoint(untrained_model, tmp_path / "ckpt.pt")
    loaded = load_checkpoint(tmp_path / "ckpt.pt")

    original = untrained_model.state_dict()
    restored = loaded.state_dict()
    assert original.keys() == restored.keys()
    for key in original:
        assert torch.equal(original[key], restored[key])


def test_loaded_model_generates_identical_output(untrained_model, tmp_path):
    expected = untrained_model.generate("SEE SPOT", max_new_tokens=4, sample=False)
    save_checkpoint(untrained_model, tmp_path / "ckpt.pt")
    loaded = load_checkpoint(tmp_path / "ckpt.pt")
    assert loaded.generate("SEE SPOT", max_new_tokens=4, sample=False) == expected


def test_loaded_model_is_in_eval_mode(untrained_model, tmp_path):
    save_checkpoint(untrained_model, tmp_path / "ckpt.pt")
    loaded = load_checkpoint(tmp_path / "ckpt.pt")
    assert loaded.training is False


def test_roundtrip_with_custom_vocab(tmp_path):
    words = ["A", "B", "C", "D"]
    vocab = Vocab(words)
    cfg = Config(vocab_size=len(vocab), block_size=4, n_embd=8, n_blocks=1)
    model = TinyLLM(cfg, vocab)

    save_checkpoint(model, tmp_path / "ckpt.pt")
    loaded = load_checkpoint(tmp_path / "ckpt.pt")
    assert loaded.vocab.words == words
    assert len(loaded.vocab) == 4
