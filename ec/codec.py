"""The tokenizer of thoughts (Next-Concept Modeling's first half, arXiv 2610.14162), as
LostVale's mind has it (tools/mind/codec.py), for a corpus.

A thought is a block of LENGTH = 24 word pieces. The encoder turns it into 24 latent vectors; a
multiscale residual quantizer writes them as levels of discrete codes, coarse to fine: one code
for the whole thought, then 2, 3, 4, 6, 8 and 12, each level coding what the levels before it
left over (the residual shrunk to the level's length, matched to the nearest entry of the level's
codebook, stretched back and taken away). The decoder turns the sum of the stretched codes back
into the word pieces.

In the game the finest level is a code for each piece; here the finest level of a thought is the
pieces themselves, which the mind predicts directly (ec/mind.py). So the codec's seven levels are
the concepts, and the decoder is taught to give the pieces back from them alone: the codes carry
the thought. Because the codes are a function of the pieces, a mind that predicts the codes and
then the pieces given them pays, in the limit, exactly the pieces' own information: the bits it
is charged (ec/bench) are a lossless code length, comparable with a token model's.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LENGTH = 24
LEVELS = (1, 2, 3, 4, 6, 8, 12)
THOUGHT_LEVELS = LEVELS + (LENGTH,)          # the mind's levels: the concepts, then the pieces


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


def shrink(x, n):
    """[B, L, D] -> [B, n, D]: each of the n the mean of its share of the L."""
    if x.shape[1] == n:
        return x
    return F.adaptive_avg_pool1d(x.transpose(1, 2), n).transpose(1, 2)


def stretch(x, n):
    """[B, m, D] -> [B, n, D] by straight lines between the m."""
    if x.shape[1] == n:
        return x
    return F.interpolate(x.transpose(1, 2), size=n, mode="linear", align_corners=False).transpose(1, 2)


class Codec(nn.Module):
    def __init__(self, vocab, width=384, latent=64, codes=1024, layers=4, heads=6):
        super().__init__()
        self.vocab, self.width, self.latent, self.codes = vocab, width, latent, codes
        self.config = dict(vocab=vocab, width=width, latent=latent, codes=codes, layers=layers, heads=heads)
        self.embed = nn.Embedding(vocab, width)
        self.where_in = nn.Parameter(torch.randn(LENGTH, width) * 0.02)
        self.encoder = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.enc_norm = nn.LayerNorm(width)
        self.to_latent = nn.Linear(width, latent)
        self.from_latent = nn.Linear(latent, width)
        self.where_out = nn.Parameter(torch.randn(LENGTH, width) * 0.02)
        self.decoder = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.dec_norm = nn.LayerNorm(width)
        self.to_vocab = nn.Linear(width, vocab)
        self.register_buffer("book", torch.randn(len(LEVELS), codes, latent) * 0.5)
        self.register_buffer("book_sum", self.book.clone())
        self.register_buffer("book_count", torch.ones(len(LEVELS), codes))

    def encode(self, tokens):
        x = self.embed(tokens) + self.where_in
        for block in self.encoder:
            x = block(x)
        return self.to_latent(self.enc_norm(x))

    def decode(self, zq):
        x = self.from_latent(zq) + self.where_out
        for block in self.decoder:
            x = block(x)
        return self.to_vocab(self.dec_norm(x))

    def nearest(self, level, x):
        book = self.book[level]
        d = (x * x).sum(-1, keepdim=True) - 2.0 * x @ book.t() + (book * book).sum(-1)
        return d.argmin(-1)

    def quantize(self, z, learn=False, decay=0.97):
        """The codes of z, level by level; what they add back up to; how far z is from that."""
        z = z.float()
        left = z
        total = torch.zeros_like(z)
        ids, commit = [], z.new_zeros(())
        for level, n in enumerate(LEVELS):
            small = shrink(left, n)
            code = self.nearest(level, small.detach())
            picked = self.book[level][code]
            commit = commit + F.mse_loss(small, picked)
            if learn:
                with torch.no_grad():
                    flat, which = small.detach().reshape(-1, self.latent), code.reshape(-1)
                    count = torch.zeros(self.codes, device=z.device).index_add_(0, which, torch.ones_like(which, dtype=torch.float))
                    total_of = torch.zeros(self.codes, self.latent, device=z.device).index_add_(0, which, flat)
                    self.book_count[level].mul_(decay).add_(count, alpha=1.0 - decay)
                    self.book_sum[level].mul_(decay).add_(total_of, alpha=1.0 - decay)
                    self.book[level] = self.book_sum[level] / self.book_count[level].clamp_min(1e-3).unsqueeze(-1)
                    dead = self.book_count[level] < 0.02
                    if dead.any():
                        take = flat[torch.randint(0, flat.shape[0], (int(dead.sum()),), device=z.device)]
                        self.book[level][dead] = take
                        self.book_sum[level][dead] = take
                        self.book_count[level][dead] = 1.0
            picked = small + (picked - small).detach()
            up = stretch(picked, LENGTH)
            total = total + up
            left = left - up.detach()
            ids.append(code)
        return ids, total, commit

    @torch.no_grad()
    def codes_of(self, tokens):
        """tokens [B, LENGTH] -> the codes of each level, and the thought as its codes add up to."""
        ids, total, _ = self.quantize(self.encode(tokens))
        return ids, total

    def from_codes(self, ids):
        total = None
        for level, code in enumerate(ids):
            up = stretch(self.book[level][code], LENGTH)
            total = up if total is None else total + up
        return total

    def running(self, ids):
        """For each of the mind's levels (the seven of codes and the pieces), what the levels of
        codes before it add up to, at LENGTH places (nothing before the first)."""
        out, total = [], None
        for level in range(len(THOUGHT_LEVELS)):
            out.append(torch.zeros(ids[0].shape[0], LENGTH, self.latent, device=ids[0].device) if total is None else total)
            if level < len(LEVELS):
                up = stretch(self.book[level][ids[level]], LENGTH)
                total = up if total is None else total + up
        return out

    def forward(self, tokens, learn=False):
        z = self.encode(tokens)
        ids, zq, commit = self.quantize(z, learn)
        return self.decode(zq), ids, commit
