"""Text generation for the Embodied Connectome and Transformer baselines.

The Embodied Connectome generates thoughts via **true Next-Concept Modeling (arXiv:2610.14162)**:
  - Encodes the prefix context ONCE into per-hop KV caches (`mind.remember`).
  - Steps coarse-to-fine through the 8 concept levels (1, 2, 3, 4, 6, 8, 12, 24), predicting
    all codes within each level IN PARALLEL while caching each level's KV states for finer
    levels (block-causal attention).
  - Decodes the cumulative latent to all 24 word pieces in ONE pass via `codec.decode`.
  - Weighs conventional vs APL-loosened creative candidate thoughts using Mushroom Body MBON
    valence (`mind.judge_candidates`).
"""
import torch
import torch.nn.functional as F

from ..codec import LENGTH


def sample(logits, temperature, generator, top_p=0.92):
    if temperature <= 0:
        return logits.argmax(-1)
    logits = logits.float() / temperature
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum = probs.cumsum(dim=-1)
        remove = (cum - probs) > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        p = torch.softmax(sorted_logits, dim=-1)
        flat = p.reshape(-1, p.shape[-1])
        pick = torch.multinomial(flat, 1, generator=generator).view(p.shape[:-1])
        return sorted_idx.gather(-1, pick[..., None]).squeeze(-1)
    p = torch.softmax(logits, dim=-1)
    flat = p.reshape(-1, p.shape[-1])
    return torch.multinomial(flat, 1, generator=generator).view(p.shape[:-1])


class Imagining:
    """True parallel coarse-to-fine NCM generation with Mushroom Body creativity & rationale."""

    def __init__(self, mind, codec, end, language=1.0, held=1.0, device="cuda"):
        self.mind, self.codec, self.end, self.device = mind.eval(), codec, end, device
        self.language, self.held = language, held

    @torch.no_grad()
    def thought_ncm(self, context_tokens, k=1, temperature=0.85, loosen=0.0, generator=None, top_p=0.92):
        """Generate k candidate 24-piece thoughts in 8 parallel coarse-to-fine NCM steps.
        context_tokens: [1, L_ctx] token ids.
        -> pieces [k, 24], ids (list of 8 [k, n_lv]), valence [k], own_nats [k]."""
        prefix_len = context_tokens.shape[1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx_kvs = self.mind.remember(context_tokens, self.language, self.held)
        kv_ctx = [(kk.expand(k, -1, -1, -1), vv.expand(k, -1, -1, -1)) for kk, vv in ctx_kvs]
        kv_cache = kv_ctx
        ids, total = [], None
        own = torch.zeros(k, device=self.device)
        for level in range(len(self.codec.levels)):
            so_far = torch.zeros(k, LENGTH, self.codec.latent, device=self.device) if total is None else total
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, kv_cache = self.mind.think_level(
                    kv_cache, prefix_len, level, so_far, self.language, self.held,
                    loosen=loosen, generator=generator,
                )
            logits_f = logits.float()
            code = sample(logits_f, temperature, generator, top_p=top_p)
            own += -torch.log_softmax(logits_f, -1).gather(-1, code[..., None]).squeeze(-1).sum(-1)
            ids.append(code)
            up = self.codec._refine_level(level, self.codec.book[level][code].float())
            total = up if total is None else total + up
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dec_logits = self.codec.decode(total)
            pieces = dec_logits.argmax(-1)
            valence = self.mind.judge_candidates(kv_ctx, prefix_len, pieces, total, self.language, self.held, noisy=False)
        return pieces, ids, valence.float(), own

    @torch.no_grad()
    def continue_text(self, context_thoughts, thoughts, mode="plain", temperature=0.85, creativity=0.5, rationale=5, seed=0):
        """Continue `context_thoughts` [n, 24] by `thoughts` more 24-piece thoughts via parallel NCM."""
        g = torch.Generator(device=self.device).manual_seed(seed)
        seq = context_thoughts.reshape(-1).to(self.device)
        start_len = seq.shape[0]
        breaches = 0
        for _ in range(thoughts):
            ctx = seq[-(16 * LENGTH):][None]
            if mode == "plain":
                pieces, _, _, _ = self.thought_ncm(ctx, 1, temperature, 0.0, g)
                chosen = pieces[0]
            else:
                plain, _, v_plain, _ = self.thought_ncm(ctx, 1, temperature, 0.0, g)
                bold, _, v_bold, _ = self.thought_ncm(ctx, max(1, rationale - 1), temperature, 2.0 * creativity, g)
                best = int(v_bold.argmax())
                margin = 2.0 * (1.0 - creativity)
                if float(v_bold[best]) > float(v_plain[0]) + margin:
                    chosen = bold[best]
                    breaches += 1
                else:
                    chosen = plain[0]
            seq = torch.cat([seq, chosen], dim=0)
            if (chosen == self.end).any():
                break
        return seq[start_len:], breaches


class Sampling:
    """Next-piece autoregressive sampling for token models (Transformer / open LLMs)."""

    def __init__(self, logits_fn, end, device="cuda"):
        self.logits_fn, self.end, self.device = logits_fn, end, device

    @torch.no_grad()
    def continue_text(self, context, pieces, k=1, temperature=0.85, seed=0):
        g = torch.Generator(device=self.device).manual_seed(seed)
        ids = context.to(self.device)[None].expand(k, -1).clone()
        own = torch.zeros(k, device=self.device)
        done = torch.zeros(k, dtype=torch.bool, device=self.device)
        for _ in range(pieces):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.logits_fn(ids)[:, -1].float()
            nxt = sample(logits, temperature, g)
            own += torch.where(done, 0.0, -torch.log_softmax(logits, -1).gather(-1, nxt[:, None]).squeeze(-1))
            nxt = torch.where(done, torch.full_like(nxt, self.end), nxt)
            done |= nxt == self.end
            ids = torch.cat([ids, nxt[:, None]], 1)
        return ids[:, context.shape[0]:], own
