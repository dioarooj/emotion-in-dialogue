"""Tokenizer for serving, without the PyTorch dependency.

Must stay identical to src/scratch/vocab.py (tests/test_serve.py checks it).
"""
from __future__ import annotations

import re

import numpy as np

TOKEN_RE = re.compile(r"[:;=8][-o']?[()dpDP\[\]/\\|]+|[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class Encoder:
    def __init__(self, itos: list[str], max_len: int):
        self.stoi = {w: i for i, w in enumerate(itos)}
        self.max_len = max_len

    def encode(self, text: str) -> tuple[list[int], float]:
        """Token ids (padded) and the share of tokens outside the vocabulary."""
        toks = tokenize(text)
        ids = [self.stoi.get(t, 1) for t in toks][: self.max_len]
        oov = (sum(i == 1 for i in ids) / len(ids)) if ids else 0.0
        return ids + [0] * (self.max_len - len(ids)), oov

    def batch(self, texts: list[str]) -> tuple[np.ndarray, list[float]]:
        rows = [self.encode(t) for t in texts]
        return np.array([r[0] for r in rows], dtype=np.int64), [r[1] for r in rows]
