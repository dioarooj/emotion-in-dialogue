"""Four emotion classifiers, all trained from random initialisation.

cnn          convolutional n-gram detectors with max-pooling (Kim, 2014)
bilstm       bidirectional LSTM with additive attention pooling
transformer  small Transformer encoder with hand-written self-attention
hier         hierarchical dialogue model: a shared BiLSTM-attention encoder
             reads the current utterance and each previous turn, then a GRU
             runs over the turn vectors, so the label can depend on context
"""
from __future__ import annotations

import torch
from torch import nn

from .layers import AttentionPooling, TransformerBlock, sinusoidal_positions


class TextCNN(nn.Module):
    def __init__(self, vocab, n_classes, emb=128, filters=128, widths=(2, 3, 4), dropout=0.4):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(emb, filters, w, padding=w - 1) for w in widths)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(filters * len(widths), n_classes)

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)                       # (B, E, L)
        mask = (x != 0).unsqueeze(1)
        pooled = []
        for conv in self.convs:
            h = torch.relu(conv(e))[:, :, : x.size(1)]
            pooled.append(h.masked_fill(~mask, -1e4).max(dim=2).values)
        return self.fc(self.drop(torch.cat(pooled, 1)))


class UtteranceEncoder(nn.Module):
    """Embedding -> BiLSTM -> attention pooling. Used alone or inside `hier`."""

    def __init__(self, vocab, emb=128, hidden=128, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.pool = AttentionPooling(2 * hidden)
        self.drop = nn.Dropout(dropout)
        self.out_dim = 2 * hidden

    def forward(self, x):
        mask = x != 0
        h, _ = self.lstm(self.drop(self.emb(x)))
        v, attn = self.pool(h, mask)
        return v, attn


class BiLSTMAttn(nn.Module):
    def __init__(self, vocab, n_classes, **kw):
        super().__init__()
        self.enc = UtteranceEncoder(vocab, **kw)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(self.enc.out_dim, n_classes)

    def forward(self, x):
        v, _ = self.enc(x)
        return self.fc(self.drop(v))


class SmallTransformer(nn.Module):
    def __init__(self, vocab, n_classes, dim=128, heads=4, layers=2, ff=256, max_len=64, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim, padding_idx=0)
        self.register_buffer("pos", sinusoidal_positions(max_len, dim), persistent=False)
        self.blocks = nn.ModuleList(TransformerBlock(dim, heads, ff, dropout) for _ in range(layers))
        self.ln = nn.LayerNorm(dim)
        self.pool = AttentionPooling(dim)
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, x):
        mask = x != 0
        # keep at least one position attendable so empty inputs don't produce NaN
        mask = mask | (~mask.any(1, keepdim=True) & (torch.arange(x.size(1), device=x.device) == 0))
        h = self.emb(x) * (self.emb.embedding_dim ** 0.5) + self.pos[: x.size(1)]
        for blk in self.blocks:
            h = blk(h, mask)
        v, _ = self.pool(self.ln(h), mask)
        return self.fc(v)


class HierarchicalContext(nn.Module):
    """x: (B, T, L) with the T-th turn being the utterance to classify."""

    def __init__(self, vocab, n_classes, hidden=128, **kw):
        super().__init__()
        self.enc = UtteranceEncoder(vocab, hidden=hidden, **kw)
        self.turn_rnn = nn.GRU(self.enc.out_dim, hidden, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(self.enc.out_dim + hidden, n_classes)

    def forward(self, x):
        B, T, L = x.shape
        v, _ = self.enc(x.reshape(B * T, L))
        v = v.view(B, T, -1)
        present = (x != 0).any(-1)                            # turns that exist
        v = v * present.unsqueeze(-1)
        ctx, _ = self.turn_rnn(v)
        # current utterance vector + the dialogue state after reading all turns
        return self.fc(self.drop(torch.cat([v[:, -1], ctx[:, -1]], dim=-1)))


MODELS = {"cnn": TextCNN, "bilstm": BiLSTMAttn, "transformer": SmallTransformer,
          "hier": HierarchicalContext}
