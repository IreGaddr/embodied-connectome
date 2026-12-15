"""The control for the connectome: the same mind (the same columns, the same sight masks, the
same thought-code objective and readouts) with the brain's hops replaced by standard transformer
blocks over dense column vectors. Trained on the same lessons, it tells apart what the
connectome's wiring costs or gives from what the objective and layout do.

A column is a vector of `width` numbers. A hop is pre-norm multi-head attention under the
mind's masks (memory columns see the memory of thoughts no later than their own; a group's
columns see the memory before its thought and the columns of their group that the levels allow),
then a SwiGLU feed-forward, each added to the column.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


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

    def _heads(self, x):
        """x [B, L, width] -> q, k, v [B, H, L, head]."""
        b, l, _ = x.shape
        q, k, v = self.qkv(x).view(b, l, 3, self.heads, self.head).permute(2, 0, 3, 1, 4)
        return q, k, v

    def _feed(self, x):
        h = self.norm2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))

    def _merge(self, o):
        b, h, l, d = o.shape
        return self.out(o.transpose(1, 2).reshape(b, l, h * d))

    def memory_only(self, x_mem, masks, threshold=256, pattern=None, pattern_state=None):
        """The hop for the memory columns alone. -> next state, and the (q, k, v) the groups read."""
        q, k, v = self._heads(self.norm1(x_mem))
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=masks["mm"].to(q.dtype))
        return self._feed(x_mem + self._merge(o)), (k, v)

    def forward(self, x_mem, x_grp, masks, threshold=256, pattern=None, pattern_state=None, r_mem=None):
        """x_mem [B, R, W] (None: worked before, and r_mem holds its keys and values at this hop),
        x_grp [B, T, G, W] -> the next states of both."""
        b, t, g, w = x_grp.shape
        live = x_mem is not None
        if live:
            x_mem, (k_mem, v_mem) = self.memory_only(x_mem, masks)
        else:
            k_mem, v_mem = r_mem
        q, k, v = self._heads(self.norm1(x_grp.reshape(b, t * g, w)))
        r = k_mem.shape[2]
        q5 = q.reshape(b, self.heads, t, g, self.head)
        k5 = k.reshape(b, self.heads, t, g, self.head)
        v5 = v.reshape(b, self.heads, t, g, self.head)
        scale = 1.0 / math.sqrt(self.head)
        own = q5 @ k5.transpose(-1, -2) * scale + masks["gg"].to(q.dtype)                     # [B, H, T, G, G]
        seen = torch.einsum("bhtgd,bhrd->bhtgr", q5, k_mem) * scale + masks["gm"].to(q.dtype)[None, None, :, None, :]
        a = torch.softmax(torch.cat([seen, own], -1).float(), dim=-1).to(q.dtype)
        o = torch.einsum("bhtgr,bhrd->bhtgd", a[..., :r], v_mem) + a[..., r:] @ v5
        x_grp = x_grp + self._merge(o.reshape(b, self.heads, t * g, self.head)).reshape(b, t, g, w)
        x_grp = self._feed(x_grp)
        return x_mem, x_grp
