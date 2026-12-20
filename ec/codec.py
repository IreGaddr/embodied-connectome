"""The tokenizer of thoughts (Next-Concept Modeling Stage 1, arXiv:2610.14162).

A thought is a block of LENGTH = 24 word pieces. A bidirectional Transformer encoder maps the
block to 24 latent vectors; a multiscale residual Vector-Quantized Autoencoder quantizes them
across 8 coarse-to-fine scales:

    LEVELS = (1, 2, 3, 4, 6, 8, 12, 24)

matching both NCM's full-resolution hierarchy (for near-exact token recovery) and Ragnavoxel's
8 heartbeat slots. At each level k:
  1. The current residual is pooled (shrunk) to length LEVELS[k].
  2. Each position is matched to the nearest entry in level k's codebook (EMA-updated with
     dead-code revival and straight-through gradient).
  3. The quantized codes are linearly upsampled back to LENGTH and passed through a learned
     per-level 1D convolutional refiner phi_k (residual depthwise/pointwise conv block).
  4. The refined contribution is added to the cumulative latent z_hat_k and subtracted from the
     residual for level k+1.

During training, nested dropout decodes both the full hierarchy (all 8 levels) and a randomly
sampled coarse prefix (1..7 levels) on every step so that coarse levels carry genuine semantic
structure while full depth recovers the exact tokens.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LENGTH = 24
LEVELS = (1, 2, 3, 4, 6, 8, 12, 24)
THOUGHT_LEVELS = LEVELS


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(4 * width, width)

    def forward(self, x):
        b, n, w = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out(a.transpose(1, 2).reshape(b, n, w))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class ConvRefiner(nn.Module):
    """Per-level 1D convolutional refiner phi_k applied after upsampling quantized codes to LENGTH.
    Initialized near identity so residual quantization is well-conditioned from step 0."""

    def __init__(self, latent, kernel=3):
        super().__init__()
        self.conv1 = nn.Conv1d(latent, latent, kernel_size=kernel, padding=kernel // 2)
        self.conv2 = nn.Conv1d(latent, latent, kernel_size=kernel, padding=kernel // 2)
        self.alpha = nn.Parameter(torch.tensor(0.2))
        nn.init.normal_(self.conv1.weight, std=0.02)
        nn.init.zeros_(self.conv1.bias)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x):
        # x: [B, LENGTH, D]
        h = x.transpose(1, 2)
        h = self.conv2(F.gelu(self.conv1(h))).transpose(1, 2)
        return x + self.alpha * h


def shrink(x, n):
    """[B, L, D] -> [B, n, D]: adaptive average pool over sequence positions."""
    if x.shape[1] == n:
        return x
    return F.adaptive_avg_pool1d(x.transpose(1, 2), n).transpose(1, 2)


def stretch(x, n):
    """[B, m, D] -> [B, n, D]: linear interpolation over sequence positions."""
    if x.shape[1] == n:
        return x
    return F.interpolate(x.transpose(1, 2), size=n, mode="linear", align_corners=False).transpose(1, 2)


class Codec(nn.Module):
    def __init__(self, vocab, width=512, latent=64, codes=1024, layers=4, heads=8, levels=LEVELS, use_refiners=True):
        super().__init__()
        levels = tuple(levels)
        self.vocab, self.width, self.latent, self.codes = vocab, width, latent, codes
        self.levels = levels
        self.use_refiners = use_refiners
        self.config = dict(vocab=vocab, width=width, latent=latent, codes=codes, layers=layers, heads=heads,
                           levels=list(levels), use_refiners=use_refiners)
        self.embed = nn.Embedding(vocab, width)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.where_in = nn.Parameter(torch.randn(LENGTH, width) * 0.02)
        self.encoder = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.enc_norm = nn.LayerNorm(width)
        self.to_latent = nn.Linear(width, latent)
        self.latent_norm = nn.LayerNorm(latent)
        if use_refiners:
            self.refiners = nn.ModuleList(ConvRefiner(latent) for _ in levels)
        else:
            self.refiners = nn.ModuleList(nn.Identity() for _ in levels)
        self.from_latent = nn.Linear(latent, width)
        self.where_out = nn.Parameter(torch.randn(LENGTH, width) * 0.02)
        self.decoder = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.dec_norm = nn.LayerNorm(width)
        self.to_vocab = nn.Linear(width, vocab, bias=False)
        # Tie decoder output weights with token embeddings for faster, cleaner reconstruction.
        self.to_vocab.weight = self.embed.weight
        self.register_buffer("book", torch.randn(len(levels), codes, latent) * 0.25)
        self.register_buffer("book_sum", self.book.clone())
        self.register_buffer("book_count", torch.ones(len(levels), codes))

    def encode(self, tokens):
        x = self.embed(tokens) + self.where_in
        for block in self.encoder:
            x = block(x)
        return self.latent_norm(self.to_latent(self.enc_norm(x)))

    def decode(self, zq):
        x = self.from_latent(zq) + self.where_out
        for block in self.decoder:
            x = block(x)
        return self.to_vocab(self.dec_norm(x))

    def nearest(self, level, x):
        book = self.book[level].float()
        xf = x.float()
        d = (xf * xf).sum(-1, keepdim=True) - 2.0 * (xf @ book.t()) + (book * book).sum(-1)
        return d.argmin(-1)

    def _refine_level(self, level, vecs):
        return self.refiners[level](stretch(vecs, LENGTH))

    def quantize(self, z, keep=None, learn=False, decay=0.97, return_partials=False):
        """Quantize z [B, LENGTH, D] across scales.
        Returns (ids, total, commit) or (ids, total, commit, partials) when return_partials=True."""
        if keep is None:
            keep = len(self.levels)
        z = z.float()
        left = z
        total = torch.zeros_like(z)
        ids, partials = [], []
        commit = z.new_zeros(())
        for level, n in enumerate(self.levels[:keep]):
            small = shrink(left, n)
            code = self.nearest(level, small.detach())
            picked = self.book[level][code].float()
            commit = commit + F.mse_loss(small, picked.detach())
            if learn:
                with torch.no_grad():
                    flat, which = small.detach().reshape(-1, self.latent), code.reshape(-1)
                    count = torch.zeros(self.codes, device=z.device).index_add_(0, which, torch.ones_like(which, dtype=torch.float))
                    total_of = torch.zeros(self.codes, self.latent, device=z.device).index_add_(0, which, flat)
                    self.book_count[level].mul_(decay).add_(count, alpha=1.0 - decay)
                    self.book_sum[level].mul_(decay).add_(total_of, alpha=1.0 - decay)
                    # Laplace smoothing prevents division instabilities on rare codes.
                    denom = self.book_count[level].clamp_min(1e-3).unsqueeze(-1)
                    self.book[level] = self.book_sum[level] / denom
                    dead = self.book_count[level] < 0.05
                    if dead.any():
                        take = flat[torch.randint(0, flat.shape[0], (int(dead.sum()),), device=z.device)]
                        # Add tiny jitter so revived entries split cleanly instead of colliding.
                        take = take + 1e-3 * torch.randn_like(take)
                        self.book[level][dead] = take
                        self.book_sum[level][dead] = take
                        self.book_count[level][dead] = 1.0
            picked_st = small + (picked - small).detach()
            up = self._refine_level(level, picked_st)
            total = total + up
            left = left - up.detach()
            ids.append(code)
            if return_partials:
                partials.append(total)
        if return_partials:
            return ids, total, commit, partials
        return ids, total, commit

    @torch.no_grad()
    def codes_of(self, tokens):
        """tokens [B, LENGTH] -> (ids list of [B, n_k], cumulative latent [B, LENGTH, D])."""
        ids, total, _ = self.quantize(self.encode(tokens))
        return ids, total

    def from_codes(self, ids):
        """Reconstruct cumulative latent [B, LENGTH, D] from a prefix (or all) of level code ids."""
        total = None
        for level, code in enumerate(ids):
            up = self._refine_level(level, self.book[level][code].float())
            total = up if total is None else total + up
        return total

    def running(self, ids):
        """For each level k in 0..len(self.levels)-1, the cumulative latent from levels < k
        (zeros before level 0), each [B, LENGTH, D]."""
        out, total = [], None
        b = ids[0].shape[0]
        dev = ids[0].device
        for level in range(len(self.levels)):
            out.append(torch.zeros(b, LENGTH, self.latent, device=dev) if total is None else total)
            if level < len(ids):
                up = self._refine_level(level, self.book[level][ids[level]].float())
                total = up if total is None else total + up
        return out

    def forward(self, tokens, keep=None, learn=False, nested_level=None):
        """Encode, quantize, decode. If nested_level is an int in 0..len(levels)-2, also returns
        decoder logits at that coarse prefix for nested-dropout training."""
        z = self.encode(tokens)
        if nested_level is not None:
            ids, zq, commit, partials = self.quantize(z, keep=keep, learn=learn, return_partials=True)
            full_logits = self.decode(zq)
            coarse_logits = self.decode(partials[nested_level])
            return full_logits, coarse_logits, ids, commit
        ids, zq, commit = self.quantize(z, keep=keep, learn=learn)
        return self.decode(zq), ids, commit
