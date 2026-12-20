"""Prepares corpus stretches for unified Connectome + NCM + Rationale training.

For each stretch of `thoughts * 24` tokens:
  - Causal token inputs `tokens` and fill mask `fill` (for exact next-token likelihood).
  - Sampled target thoughts `ncm_indices` with their frozen NCM codec codes (`ncm_targets`),
    corrupted-prefix `ncm_so_far` (robustness to early-level slips during parallel NCM
    generation, arXiv:2610.14162), and clean latents.
  - Positive & near-miss candidate thoughts (token perturbations, mixed-level concepts, and
    other thoughts) for symmetric Mushroom Body rationale (MBON valence) training.
"""
import torch

from .codec import LENGTH, LEVELS, Codec
from .data import fill_mask


def load_codec(path, device="cuda"):
    s = torch.load(path, weights_only=False, map_location="cpu")
    cfg = dict(s["config"])
    valid = {k: v for k, v in cfg.items() if k in ("vocab", "width", "latent", "codes", "layers", "heads", "levels", "use_refiners")}
    codec = Codec(**valid)
    codec.load_state_dict(s["model"])
    return codec.to(device).eval().requires_grad_(False)


def perturb(tokens, g, vocab_pool):
    """Create a near-miss thought by swapping adjacent tokens, substituting 1-3 tokens, or deleting 1."""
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
    def __init__(self, codec, thoughts, ncm_thoughts=3, negatives=2, corrupt=0.4, seed=5):
        self.codec = codec
        self.thoughts = thoughts
        self.ncm_thoughts = ncm_thoughts
        self.negatives = negatives
        self.corrupt = corrupt
        self.g = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def lesson(self, tokens, device="cuda"):
        """tokens [B, thoughts * 24] -> dict for token stream, NCM concept stream, and rationale."""
        b = tokens.shape[0]
        s = self.thoughts
        t_full = tokens.to(device)
        t = t_full.view(b, s, LENGTH)
        fill = fill_mask(t_full)

        # Pick target thoughts (1..s-1) to train NCM block-causal prediction on this step.
        n_pick = min(self.ncm_thoughts, s - 1) if self.ncm_thoughts > 0 else 0
        ncm_items = []
        if n_pick > 0:
            chosen_idx = torch.randperm(s - 1, generator=self.g)[:n_pick].tolist()
            chosen_idx = [i + 1 for i in sorted(chosen_idx)]
            sel = torch.stack([t[:, idx] for idx in chosen_idx], dim=1)             # [B, n_pick, 24]
            flat = sel.reshape(b * n_pick, LENGTH)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ids, latents = self.codec.codes_of(flat)
            latents = latents.float().view(b, n_pick, LENGTH, -1)
            so_ids = [c.clone() for c in ids]
            if self.corrupt > 0:
                n = so_ids[0].shape[0]
                on = torch.rand(n, 1, device=device) < self.corrupt
                for lv, code in enumerate(so_ids):
                    rate = torch.rand(n, 1, device=device) * 0.25 * (1.0 - lv / len(self.codec.levels)) * on
                    wrong = torch.rand(code.shape, device=device) < rate
                    if wrong.any():
                        code[wrong] = torch.randint(0, self.codec.codes, (int(wrong.sum()),), device=device)
            running = self.codec.running(so_ids)
            ids_by_pick = [c.view(b, n_pick, -1) for c in ids]
            run_by_pick = [r.float().view(b, n_pick, LENGTH, -1) for r in running]
            for j, idx in enumerate(chosen_idx):
                ncm_items.append({
                    "thought_idx": idx,
                    "targets": [c[:, j] for c in ids_by_pick],
                    "so_far": [r[:, j] for r in run_by_pick],
                    "tokens": t[:, idx],
                    "latent": latents[:, j],
                })

        # Build symmetric positive / negative near-miss pairs for Mushroom Body rationale.
        rationale_items = []
        if self.negatives > 0 and ncm_items:
            k_neg = min(self.negatives, len(ncm_items))
            pool = t_full.reshape(-1).cpu()
            for j in range(k_neg):
                item = ncm_items[j]
                idx = item["thought_idx"]
                pos_tok = item["tokens"]
                pos_lat = item["latent"]
                # Half token near-misses, half mismatched real thoughts from elsewhere in batch/stretch
                if int(torch.randint(0, 2, (1,), generator=self.g)) == 0:
                    neg_tok = perturb(pos_tok.cpu(), self.g, pool).to(device)
                else:
                    other_idx = (idx % (s - 1)) + 1
                    if other_idx == idx:
                        other_idx = 1 if idx > 1 else s - 1
                    shift = 1 if b > 1 else 0
                    neg_tok = torch.roll(t[:, other_idx], shifts=shift, dims=0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, neg_lat = self.codec.codes_of(neg_tok)
                differs = (neg_tok != pos_tok).any(dim=-1)
                rationale_items.append({
                    "thought_idx": idx,
                    "pos_tokens": pos_tok,
                    "pos_latent": pos_lat,
                    "neg_tokens": neg_tok,
                    "neg_latent": neg_lat.float(),
                    "neg_valid": differs,
                })

        return {"tokens": t_full, "fill": fill, "ncm": ncm_items, "rationale": rationale_items}
