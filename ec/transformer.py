"""The traditional LLM the Embodied Connectome is measured against: a decoder-only transformer
of today's usual make (pre-norm RMSNorm blocks, rotary positions, SwiGLU feed-forward, causal
attention by fused kernels, tied input and output embeddings), trained on the same word pieces
of the same corpus, next piece by next piece."""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    vocab: int = 16384
    width: int = 768
    layers: int = 12
    heads: int = 12
    context: int = 408
    hidden: int = 0          # SwiGLU width (0: 8/3 of the width, to a multiple of 64)

    def ffn(self):
        return self.hidden or int(math.ceil(self.width * 8 / 3 / 64) * 64)


class RMSNorm(nn.Module):
    def __init__(self, n, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(n))

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


def rotary(n, dim, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(n, device=device).float()
    f = torch.outer(t, inv)
    return f.cos(), f.sin()


def apply_rotary(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    c, s = cos[: x.shape[-2]], sin[: x.shape[-2]]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, c: TransformerConfig):
        super().__init__()
        self.heads = c.heads
        self.n1 = RMSNorm(c.width)
        self.qkv = nn.Linear(c.width, 3 * c.width, bias=False)
        self.proj = nn.Linear(c.width, c.width, bias=False)
        self.n2 = RMSNorm(c.width)
        self.gate = nn.Linear(c.width, c.ffn(), bias=False)
        self.up = nn.Linear(c.width, c.ffn(), bias=False)
        self.down = nn.Linear(c.ffn(), c.width, bias=False)

    def forward(self, x, cos, sin):
        b, t, w = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        q, k = apply_rotary(q, cos, sin).to(v.dtype), apply_rotary(k, cos, sin).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, w))
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class Transformer(nn.Module):
    def __init__(self, c: TransformerConfig):
        super().__init__()
        self.config = c
        self.embed = nn.Embedding(c.vocab, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = RMSNorm(c.width)
        self.apply(self._init)
        for b in self.blocks:
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * c.layers))
            nn.init.normal_(b.down.weight, std=0.02 / math.sqrt(2 * c.layers))
        self._rot = {}

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def rot(self, device):
        key = str(device)
        if key not in self._rot:
            self._rot[key] = rotary(self.config.context, self.config.width // self.config.heads, device)
        return self._rot[key]

    def forward(self, tokens):
        """tokens [B, T] -> scores of the next piece at each place [B, T, vocab]."""
        cos, sin = self.rot(tokens.device)
        x = self.embed(tokens)
        for b in self.blocks:
            x = b(x, cos, sin)
        return self.norm(x) @ self.embed.weight.t().to(x.dtype)

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        return {"total": total, "embedding": self.embed.weight.numel(), "non_embedding": total - self.embed.weight.numel()}
