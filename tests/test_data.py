import numpy as np
import pytest

from tinygpt.config import ModelConfig
from tinygpt.data import (
    BOS, EOS, TokenWindows, articles, encode, load_tokenizer, small_bpe, small_encode, train_tokenizer,
)


def test_small_bpe_ties_and_no_overlap():
    assert small_bpe(["aa", "ab"], 4) == [("a", "a"), ("a", "b")]
    assert small_encode("aaa", [("a", "a")]) == ("aa", "a")
    assert "".join(small_encode("aba", small_bpe(["aba"] * 3, 5))) == "aba"


def test_tokenizer_roundtrip_and_artifact(tmp_path):
    train = ["  Plain\ttext\n", "汉语🙂", "coöperate", "same same same"]
    tokenizer = train_tokenizer(iter(train), 300)
    assert 260 <= tokenizer.get_vocab_size() <= 300
    for text in train + ["", "Ω\xf0\n上\t", "🧪"]:
        assert tokenizer.decode(encode(tokenizer, text)) == text
    with pytest.raises(ValueError, match="reserved"):
        encode(tokenizer, "ordinary <eos> literal")
    path = tmp_path / "bpe.json"
    tokenizer.save(str(path))
    assert encode(load_tokenizer(path), train[-1]) == encode(tokenizer, train[-1])
    with pytest.raises(ValueError, match="SHA256"):
        load_tokenizer(path, "0" * 64)


def test_windows_shift_once_and_do_not_cross_documents():
    flat = np.array([BOS, 12, 13, EOS, BOS, 19, 21, 22, 24, EOS])
    ds = TokenWindows(flat, np.array([0, 4, 10]), 3)
    assert len(ds) == 2
    assert ds.dropped_targets == 2
    assert ds.total_targets == 8
    assert [part.tolist() for part in ds[0]] == [[BOS, 12, 13], [12, 13, EOS]]
    assert [part.tolist() for part in ds[1]] == [[BOS, 19, 21], [19, 21, 22]]
    with pytest.raises(IndexError):
        ds[2]


def test_article_boundaries_keep_sections():
    docs = list(articles(["\n", " = First = \n", " para\n", " = = Inner = =\n", " = Next =\n", "next\n"]))
    assert [a[0] for a in docs] == ["First", "Next"]
    assert "Inner" in docs[0][1]
    with pytest.raises(ValueError, match="before"):
        list(articles(["unassigned"]))


@pytest.mark.parametrize("kwargs", [{"n_heads": True}, {"d_model": 9}, {"dropout": float("nan")}, {"context": 0}])
def test_model_config_rejects_invalid_types_and_shapes(kwargs):
    fields = dict(vocab_size=30, d_model=16, n_heads=2, n_layers=2, context=32)
    with pytest.raises(ValueError):
        ModelConfig(**(fields | kwargs))
