"""Unit tests for the from-scratch PyTorch models and the DailyDialog loader.

Run with: python -m pytest tests/
"""
from pathlib import Path

import pytest
import torch

from src.data import dailydialog_to_frame, load_dailydialog_txt
from src.labels import LABELS
from src.scratch.layers import AttentionPooling, MultiHeadSelfAttention
from src.scratch.models import MODELS
from src.scratch.train import make_inputs
from src.scratch.vocab import Vocab, tokenize

V, C = 50, len(LABELS)


def test_tokenize_keeps_emoticons_and_contractions():
    assert tokenize("I can't believe it :) !!") == ["i", "can't", "believe", "it", ":)", "!", "!"]


def test_vocab_padding_and_unknown():
    vocab = Vocab(["a b a b c"], min_freq=2)
    assert vocab.itos[:2] == ["<pad>", "<unk>"]
    ids = vocab.encode("a c b", max_len=5)
    assert ids[1] == 1  # "c" appears once, below min_freq
    assert ids[3:] == [0, 0]
    assert vocab.encode("a " * 10, max_len=4) == [vocab.stoi["a"]] * 4


@pytest.mark.parametrize("name", ["cnn", "bilstm", "transformer"])
def test_utterance_models_output_shape(name):
    kw = {"max_len": 12} if name == "transformer" else {}
    model = MODELS[name](V, C, **kw).eval()
    x = torch.randint(1, V, (4, 12))
    x[0, 3:] = 0
    x[1] = 0  # an empty utterance must not produce NaN
    out = model(x)
    assert out.shape == (4, C)
    assert torch.isfinite(out).all()


def test_hierarchical_model_output_shape():
    model = MODELS["hier"](V, C).eval()
    x = torch.randint(1, V, (3, 3, 10))
    x[0, :2] = 0  # missing context turns are all padding
    out = model(x)
    assert out.shape == (3, C)
    assert torch.isfinite(out).all()


def test_attention_pooling_ignores_padding():
    torch.manual_seed(0)
    pool = AttentionPooling(8)
    h = torch.randn(1, 5, 8)
    mask = torch.tensor([[True, True, True, False, False]])
    v1, a = pool(h, mask)
    h2 = h.clone()
    h2[0, 3:] = 100.0  # changing padded positions must not change the output
    v2, _ = pool(h2, mask)
    assert torch.allclose(v1, v2)
    assert a[0, 3:].sum() == 0
    assert torch.isclose(a.sum(), torch.tensor(1.0))


def test_self_attention_ignores_padding():
    torch.manual_seed(0)
    attn = MultiHeadSelfAttention(16, 4, dropout=0.0).eval()
    x = torch.randn(1, 6, 16)
    mask = torch.tensor([[True] * 4 + [False] * 2])
    y1 = attn(x, mask)
    x2 = x.clone()
    x2[0, 4:] = 50.0
    y2 = attn(x2, mask)
    assert torch.allclose(y1[0, :4], y2[0, :4], atol=1e-5)


@pytest.mark.parametrize("name", ["cnn", "bilstm", "transformer", "hier"])
def test_models_can_overfit_a_tiny_batch(name):
    """A sanity check for the whole forward/backward path."""
    torch.manual_seed(0)
    kw = {"max_len": 8} if name == "transformer" else {}
    model = MODELS[name](V, C, **kw)
    shape = (C, 2, 8) if name == "hier" else (C, 8)
    x = torch.randint(1, V, shape)
    y = torch.arange(C)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(150):
        loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    assert (model(x).argmax(-1) == y).all()


def test_dailydialog_txt_loader(tmp_path: Path):
    (tmp_path / "dialogues_test.txt").write_text(
        "Hi there ! __eou__ Hello . __eou__\nI hate this . __eou__ Why ? __eou__ It broke . __eou__\n")
    (tmp_path / "dialogues_emotion_test.txt").write_text("0 4\n1 0 5\n")
    dialogs, emotions = load_dailydialog_txt(tmp_path, "test")
    assert dialogs[1] == ["I hate this .", "Why ?", "It broke ."]
    df = dailydialog_to_frame(dialogs, emotions, context_turns=2)
    assert len(df) == 5
    assert df.loc[4, "context"] == "I hate this . </s> Why ?"
    assert df["label"].tolist() == ["neutral", "joy", "anger", "neutral", "sadness"]


def test_dailydialog_txt_loader_rejects_mismatched_labels(tmp_path: Path):
    (tmp_path / "dialogues_test.txt").write_text("A . __eou__ B . __eou__\n")
    (tmp_path / "dialogues_emotion_test.txt").write_text("0\n")
    with pytest.raises(ValueError):
        load_dailydialog_txt(tmp_path, "test")


def test_hier_inputs_left_pad_missing_context():
    df = dailydialog_to_frame([["one two", "three", "four"]], [[0, 0, 0]], context_turns=2)
    vocab = Vocab(["one two three four"] * 2)
    x = make_inputs(df, vocab, "hier", turns=3)
    assert x.shape == (3, 3, 50)
    assert (x[0, :2] == 0).all() and (x[0, 2, :2] != 0).all()  # first turn: no context
    assert (x[2, 0, :2] == torch.tensor([vocab.stoi["one"], vocab.stoi["two"]])).all()
