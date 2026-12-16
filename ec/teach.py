"""Stretches of the corpus made into what the Embodied Connectome is taught from: the thoughts'
codes (the tokenizer of thoughts, frozen), the memories, the heard pieces, the thought so far
for every level, and the near misses rationale is taught on."""
import numpy as np
import torch

from .codec import LENGTH, LEVELS, THOUGHT_LEVELS, Codec, stretch
from .data import fill_mask
from .mind import PIECES

NEAR_MISS, MIXED, ANOTHER = 0, 1, 2


def load_codec(path, device="cuda"):
    s = torch.load(path, weights_only=False, map_location="cpu")
    codec = Codec(**s["config"])
    codec.load_state_dict(s["model"])
    return codec.to(device).eval().requires_grad_(False)


def running_of(codec, ids):
    """For each of the eight levels, what the codes before it add up to [N, LENGTH, latent]."""
    return codec.running(ids)


def perturb(tokens, g, vocab_pool):
    """A near miss of each thought: a few of its pieces changed (two swapped, one to three put
    in from elsewhere, or one left out and the rest moved up)."""
    t = tokens.clone()
    n = t.shape[0]
    how = torch.randint(0, 3, (n,), generator=g)
    for i in range(n):
        if how[i] == 0:
            p = int(torch.randint(0, LENGTH - 1, (1,), generator=g))
            t[i, p], t[i, p + 1] = tokens[i, p + 1], tokens[i, p]
        elif how[i] == 1:
            k = int(torch.randint(1, 4, (1,), generator=g))
            at = torch.randperm(LENGTH, generator=g)[:k]
            t[i, at] = vocab_pool[torch.randint(0, len(vocab_pool), (k,), generator=g)]
        else:
            p = int(torch.randint(0, LENGTH, (1,), generator=g))
            row = torch.cat([tokens[i, :p], tokens[i, p + 1:], vocab_pool[torch.randint(0, len(vocab_pool), (1,), generator=g)]])
            t[i] = row
    return t


class Teacher:
    def __init__(self, codec, thoughts, negatives, corrupt=0.5, seed=5):
        self.codec, self.thoughts, self.negatives, self.corrupt = codec, thoughts, negatives, corrupt
        self.g = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def lesson(self, tokens, device="cuda"):
        """tokens [B, thoughts*24] -> the mind's inputs and what it should answer."""
        b = tokens.shape[0]
        s = self.thoughts
        t = tokens.view(b, s, LENGTH).to(device)
        flat = t.reshape(b * s, LENGTH)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ids, total = self.codec.codes_of(flat)
        total = total.float().view(b, s, LENGTH, -1)
        ids = [i.view(b, s, -1) for i in ids]
        memory = total[:, :-1]
        heard = t[:, :-1]
        targets = [i[:, 1:] for i in ids] + [t[:, 1:]]
        true_ids = [i[:, 1:].reshape(b * (s - 1), -1) for i in ids]
        so_ids = [i.clone() for i in true_ids]
        if self.corrupt > 0:
            # (as the game's trainer: on some thoughts the levels so far hold a few wrong codes,
            # so that a thought imagined level by level is not thrown by an early slip)
            n = so_ids[0].shape[0]
            on = (torch.rand(n, 1, device=device) < self.corrupt)
            for level, code in enumerate(so_ids):
                rate = torch.rand(n, 1, device=device) * 0.3 * (1.0 - level / len(LEVELS)) * on
                wrong = torch.rand(code.shape, device=device) < rate
                code[wrong] = torch.randint(0, self.codec.codes, (int(wrong.sum()),), device=device)
        so_far = [r.view(b, s - 1, LENGTH, -1) for r in self.codec.running(so_ids)]
        when = torch.arange(1, s, device=device)
        valence_label = torch.ones(b, s - 1, device=device)
        spoken = t[:, 1:]                                   # each target thought's own pieces
        if self.negatives:
            # Near misses come in as more groups of the stretch, each standing in for one of its
            # thoughts (the same places in every row, as the columns' sight is one for the batch).
            k = self.negatives
            rows = torch.arange(b, device=device)[:, None]
            pick = torch.randint(1, s, (k,), generator=self.g).to(device)[None, :].expand(b, k)
            kind = torch.randint(0, 3, (b, k), generator=self.g).to(device)
            other_b = torch.randint(0, b, (b, k), generator=self.g).to(device)
            other_s = torch.randint(1, s, (b, k), generator=self.g).to(device)
            same = (other_b == rows) & (other_s == pick)
            other_s = torch.where(same, (other_s % (s - 1)) + 1, other_s)
            truth = t[rows, pick]                                                            # [B, K, LENGTH]
            near = perturb(truth.reshape(-1, LENGTH).cpu(), self.g, flat.reshape(-1).cpu()).to(device).view(b, k, LENGTH)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                near_ids, _ = self.codec.codes_of(near.reshape(-1, LENGTH))
            cut = torch.randint(1, len(LEVELS), (b, k), generator=self.g).to(device)
            neg_ids = []
            differs = torch.zeros(b, k, dtype=torch.bool, device=device)
            for level in range(len(LEVELS)):
                own = ids[level][rows, pick]
                other = ids[level][other_b, other_s]
                nm = near_ids[level].view(b, k, -1)
                mixed = torch.where((level >= cut)[..., None], other, own)
                code = torch.where((kind == NEAR_MISS)[..., None], nm, torch.where((kind == MIXED)[..., None], mixed, other))
                differs |= (code != own).any(-1)
                neg_ids.append(code)
            neg_so = [r.view(b, k, LENGTH, -1) for r in self.codec.running([c.reshape(b * k, -1) for c in neg_ids])]
            so_far = [torch.cat([a, n], 1) for a, n in zip(so_far, neg_so)]
            heard = torch.cat([heard, t[rows, pick - 1]], 1)
            # what a near miss says: its pieces; another's thought, the other's; a mix of codes,
            # the true pieces (its codes are what is wrong)
            said = torch.where((kind == NEAR_MISS)[..., None], near, torch.where((kind == ANOTHER)[..., None], t[other_b, other_s], truth))
            spoken = torch.cat([spoken, said], 1)
            when = torch.cat([when, pick[0]])
            # (a near miss whose codes all came out as the truth's is no miss: -1, not taught)
            valence_label = torch.cat([valence_label, torch.where(differs, 0.0, -1.0)], 1)
        fill = fill_mask(t[:, 1:].reshape(b, -1)).view(b, s - 1, LENGTH)
        return {"memory": memory, "heard": heard, "so_far": so_far, "when": when, "targets": targets, "valence": valence_label, "fill": fill,
                "spoken": spoken, "memory_pieces": t[:, :-1]}
