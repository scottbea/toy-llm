import pytest

from toy_llm.vocab import DEFAULT_VOCAB, VOCAB_WORDS, Vocab


def test_default_vocab_size():
    assert len(DEFAULT_VOCAB) == 68
    assert len(VOCAB_WORDS) == 68


def test_vocab_has_no_duplicates():
    assert len(set(VOCAB_WORDS)) == len(VOCAB_WORDS)


def test_encode_decode_roundtrip():
    text = "SEE SPOT RUN"
    ids = DEFAULT_VOCAB.encode(text)
    assert DEFAULT_VOCAB.decode(ids) == text


def test_encode_is_case_insensitive():
    assert DEFAULT_VOCAB.encode("see spot") == DEFAULT_VOCAB.encode("SEE SPOT")


def test_encode_maps_to_expected_ids():
    vocab = Vocab(["A", "B", "C"])
    assert vocab.encode("a c b") == [0, 2, 1]


def test_encode_unknown_token_raises():
    with pytest.raises(ValueError, match="Unknown token"):
        DEFAULT_VOCAB.encode("SEE QUUX")


def test_stoi_itos_are_inverses():
    for word, idx in DEFAULT_VOCAB.stoi.items():
        assert DEFAULT_VOCAB.itos[idx] == word
