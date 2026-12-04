"""Permutation-invariant set transformer for the number game, plus an on-GPU training sampler."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bayes import N_MAX
from .env import N

PAD, CLS = N, N + 1  # tokens 0..99 <-> numbers 1..100

SIZES = {  # name: (d_model, n_layers, n_heads)
    "S": (64, 2, 4),
    "M": (128, 5, 4),
    "L": (320, 8, 8),
}


class NumberGameNet(nn.Module):
    """Learned embeddings for 1..100, no positional encodings, CLS token readout, 100 sigmoids."""

    def __init__(self, d=128, layers=4, heads=4):
        super().__init__()
        self.emb = nn.Embedding(N + 2, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, N)

    def forward(self, tokens, return_hidden=False):
        """tokens: (B, k) long in 0..99 or PAD. Returns logits (B,100)."""
        B = tokens.shape[0]
        x = torch.cat([torch.full((B, 1), CLS, device=tokens.device, dtype=tokens.dtype), tokens], 1)
        pad = x == PAD
        h = self.enc(self.emb(x), src_key_padding_mask=pad)
        z = self.norm(h[:, 0])
        out = self.head(z)
        return (out, z) if return_hidden else out


def n_params(m):
    return sum(p.numel() for p in m.parameters())


class Sampler:
    """Sample (X, s): s ~ w, n = min(U{1..6}, |s|), X = n distinct uniform members of s."""

    def __init__(self, S: np.ndarray, w: np.ndarray, device):
        self.S = torch.as_tensor(S, dtype=torch.bool, device=device)
        self.w = torch.as_tensor(w / w.sum(), dtype=torch.float32, device=device)
        self.sizes = self.S.sum(1)
        self.device = device

    def sample(self, B, gen=None):
        idx = torch.multinomial(self.w, B, replacement=True, generator=gen)
        mem = self.S[idx]
        u = torch.randint(1, N_MAX + 1, (B,), device=self.device, generator=gen)
        n = torch.minimum(u, self.sizes[idx])
        keys = torch.rand(B, N, device=self.device, generator=gen)
        keys = keys.masked_fill(~mem, 2.0)
        order = keys.argsort(1)[:, :N_MAX]
        pos = torch.arange(N_MAX, device=self.device)[None]
        tokens = torch.where(pos < n[:, None], order, torch.full_like(order, PAD))
        return tokens, mem.float(), idx


def tokens_from_examples(examples: list[list[int]], device) -> torch.Tensor:
    t = torch.full((len(examples), N_MAX), PAD, dtype=torch.long)
    for i, ex in enumerate(examples):
        ex = sorted(set(ex))
        assert len(ex) <= N_MAX
        t[i, :len(ex)] = torch.tensor(ex) - 1
    return t.to(device)


def tokens_to_multihot(tokens: torch.Tensor) -> torch.Tensor:
    X = torch.zeros(tokens.shape[0], N + 1, device=tokens.device)
    X.scatter_(1, tokens, 1.0)
    return X[:, :N]


@torch.no_grad()
def predict(model, tokens, chunk=4096):
    model.eval()
    out = [torch.sigmoid(model(tokens[i:i + chunk]).float()) for i in range(0, len(tokens), chunk)]
    return torch.cat(out)


def bce(p, y, eps=1e-7):
    p = p.clamp(eps, 1 - eps)
    return F.binary_cross_entropy(p, y).item()


# ---------- phase 2 (E5): input encodings ----------

class NumberEncoder(nn.Module):
    """Input embedding for tokens 0..99 (numbers 1..100) plus PAD/CLS.
    enc: 'token' (learned per number), 'mag' (value + Fourier periods 2,5,10,100 -> linear),
         'digit' (tens + units embeddings summed), 'magdigit' (mag + digit summed).
    PAD and CLS always have their own learned vectors."""

    def __init__(self, d, enc="token"):
        super().__init__()
        self.enc = enc
        self.special = nn.Embedding(2, d)
        n = torch.arange(1, N + 1).float()
        if enc == "token":
            self.tok = nn.Embedding(N, d)
        if enc in ("mag", "magdigit"):
            feats = [n[:, None] / N]
            for P in (2, 5, 10, 100):
                feats += [torch.cos(2 * torch.pi * n / P)[:, None], torch.sin(2 * torch.pi * n / P)[:, None]]
            self.register_buffer("mag_feats", torch.cat(feats, 1))
            self.mag = nn.Linear(self.mag_feats.shape[1], d)
        if enc in ("digit", "magdigit"):
            self.register_buffer("tens", (n.long() // 10))   # 0..10
            self.register_buffer("units", (n.long() % 10))
            self.tens_emb = nn.Embedding(11, d)
            self.units_emb = nn.Embedding(10, d)

    def number_table(self):
        parts = []
        if self.enc == "token":
            parts.append(self.tok.weight)
        if self.enc in ("mag", "magdigit"):
            parts.append(self.mag(self.mag_feats))
        if self.enc in ("digit", "magdigit"):
            parts.append(self.tens_emb(self.tens) + self.units_emb(self.units))
        return sum(parts)

    def forward(self, x):
        table = torch.cat([self.number_table(), self.special.weight], 0)  # rows 100=PAD, 101=CLS
        return table[x]


class NumberGameNetEnc(NumberGameNet):
    """NumberGameNet with a configurable input encoding (output head unchanged: 100 learned rows)."""

    def __init__(self, d=128, layers=5, heads=4, enc="token"):
        super().__init__(d, layers, heads)
        self.emb = NumberEncoder(d, enc)
