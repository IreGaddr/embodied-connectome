"""Standard Transformer control hop (ec/dense.py) with the same forward_seq interface as
BrainHop, for clean ablations of the FlyEM connectome + membrane physics vs standard dense blocks."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .connectome import apply_rope


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * self.gain.to(x.dtype)


class DenseHop(nn.Module):
    def __init__(self, width, heads, depth):
        super().__init__()
        self.width, self.heads, self.head = width, heads, width // heads
        self.norm1 = RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.norm2 = RMSNorm(width)
        hidden = int(8 * width / 3 / 64) * 64
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        for lin in (self.qkv, self.gate, self.up):
            nn.init.normal_(lin.weight, std=0.02)
        for lin in (self.out, self.down):
            nn.init.normal_(lin.weight, std=0.02 / math.sqrt(2 * depth))

    def rates(self, x):
        return self.norm1(x)

    def forward_seq(self, x, cos=None, sin=None, attn_mask=None, is_causal=False, threshold=256,
                    pattern=None, pattern_state=None, kv_prefix=None, return_kv=False, extra=None):
        b, l, w = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(b, l, 3, self.heads, self.head).permute(2, 0, 3, 1, 4)
        if cos is not None:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        k_new, v_new = k, v
        if kv_prefix is not None:
            k = torch.cat([kv_prefix[0], k], dim=2)
            v = torch.cat([kv_prefix[1], v], dim=2)
        if attn_mask is not None and attn_mask.dtype != torch.bool:
            attn_mask = attn_mask.to(q.dtype)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        x = x + self.out(o.transpose(1, 2).reshape(b, l, w))
        h2 = self.norm2(x)
        x = x + self.down(F.silu(self.gate(h2)) * self.up(h2))
        if return_kv:
            return x, (k_new, v_new)
        return x
