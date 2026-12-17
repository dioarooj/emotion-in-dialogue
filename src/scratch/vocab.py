"""A small word-level tokenizer and vocabulary built from the training data."""
from __future__ import annotations

import re
from collections import Counter

import torch

# Emoticons, words (with apostrophes), and single punctuation marks.
TOKEN_RE = re.compile(r"[:;=8][-o']?[()dpDP\[\]/\\|]+|[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")
PAD, UNK = "<pad>", "<unk>"


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class Vocab:
    def __init__(self, texts, min_freq: int = 2, max_size: int = 30000):
        counts = Counter(tok for t in texts for tok in tokenize(t))
        words = [w for w, c in counts.most_common(max_size) if c >= min_freq]
        self.itos = [PAD, UNK] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.stoi.get(tok, 1) for tok in tokenize(text)][:max_len]
        return ids + [0] * (max_len - len(ids))

    def batch(self, texts, max_len: int) -> torch.Tensor:
        return torch.tensor([self.encode(t, max_len) for t in texts], dtype=torch.long)
