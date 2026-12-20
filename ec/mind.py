"""The Embodied Connectome Mind: FlyEM male CNS wiring + living conductance-based membranes +
ephaptic fields + biological Mushroom Body + Next-Concept Modeling (arXiv:2610.14162) +
headless Ragnavoxel sensory-motor embodiment.

Unified, zero-waste architecture:
  1. Causal Context Stream (`forward_tokens`):
     Processes each token as ONE FlyEM brain column (7,410 cell kinds) with RoPE + fused
     FlashAttention, exact FlyEM sparse excitatory/inhibitory conductance synapses, aminergic
     gain tuning, dendritic SwiGLU, ephaptic field, and Mushroom Body. Produces exact,
     zero-leakage next-token logits (for fair bits-per-byte / BLiMP / LAMBADA / reasoning
     evaluation against regular transformers) AND compact per-hop KV caches.
  2. True NCM Block-Causal Concept Stream (`forward_concepts` / `think_level`):
     Faithful to arXiv:2610.14162 Stage 2. Given prefix context KVs up to thought t, predicts
     all 8 coarse-to-fine levels (1, 2, 3, 4, 6, 8, 12, 24 = 60 columns) in parallel during
     training under a strict block-causal mask: level k attends to all prefix tokens, all
     coarser levels 0..k-1, and bidirectionally within level k (never to levels > k).
     At inference, `think_level` steps level-by-level (8 parallel steps + 1 codec decode =
     24 tokens in 8 steps, mathematically matching training forward).
  3. Mushroom Body Rationale (`judge_candidates`):
     Scores symmetric candidate thoughts (24 columns holding candidate tokens + cumulative
     NCM latent) attending to prefix context, reading valence from the 37 FlyEM MBON cell
     kinds. Supports APL-loosened creative sampling + rationale selection.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .codec import LENGTH, LEVELS, THOUGHT_LEVELS, shrink
from .connectome import BrainHop, StaticHop, rotary_table, share_threshold
from .geometry import HUMAN_OUT, brain_field, load_human_geometry
from .human_anatomy import cortical_region_groups
from .pattern import MushroomBody, PatternSynapses
from .plan import BRAIN, INNER

NCM_COLS = sum(LEVELS)     # 1+2+3+4+6+8+12+24 = 60 columns per thought


@dataclass
class MindConfig:
    thoughts: int = 17               # stretch length = 17 * 24 = 408 tokens
    hops: int = 10                   # 10 serial biophysical hops (all active from Hop 0)
    rank: int = 192                  # cross-region white-matter association SwiGLU width
    d_attn: int = 768                # white-matter axonal attention width (factored pyramidal bundle)
    heads: int = 12                  # 12 heads x 64 head_dim = 768
    entry: int = 768                 # input embedding width (tied with output readout)
    read: int = 768                  # readout hidden width (matches entry for weight tying)
    pattern_hops: tuple = (3, 7)     # hops equipped with a Mushroom Body
    pattern: PatternSynapses = field(default_factory=PatternSynapses)
    checkpoint: bool = False         # optional activation checkpointing
    living: bool = True              # living conductance-based membrane physics
    embodied: bool = True            # Ragnavoxel eyes, body, ears, nose, balance, inner senses
    ephaptic: bool = True            # 3D extracellular volume-conductor field
    human_geometry: bool = True      # expand FlyEM connectome & 3D geometry to 1.45 kg human anatomy (Nerves.cpp)
    cortical_rank: int = 640         # regional human cortical microcircuit budget (proportioned by human lobe mass)
    field_modes: int = 256
    network: str = "connectome"      # or "transformer" for dense ablation
    width: int = 1024                # column width when network == "transformer"
    tie_embeddings: bool = True      # tie word embedding and token readout weights

    def to_dict(self):
        d = dict(self.__dict__)
        d["pattern"] = self.pattern.to_dict()
        d["pattern_hops"] = list(self.pattern_hops)
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d)
        pat = dict(d["pattern"])
        d["pattern"] = PatternSynapses(**{k: v for k, v in pat.items() if k in PatternSynapses.__dataclass_fields__})
        d["pattern_hops"] = tuple(d["pattern_hops"])
        valid = {k: v for k, v in d.items() if k in MindConfig.__dataclass_fields__}
        return MindConfig(**valid)


def ncm_level_ids(levels=LEVELS):
    """Level index [0..len(levels)-1] for each of the sum(levels) NCM concept columns."""
    return [lv for lv, n in enumerate(levels) for _ in range(n)]


def ncm_local_positions(levels=LEVELS):
    """Token-aligned local position in [0, LENGTH-1] for each of the sum(levels) NCM columns."""
    pos = []
    for n in levels:
        for i in range(n):
            pos.append(min(LENGTH - 1, int((i + 0.5) * LENGTH / n)))
    return pos


def ncm_block_causal_mask(levels=LEVELS, device="cpu"):
    """True where concept column p may attend to concept column q:
    strictly block-causal across scales (level[q] <= level[p], bidirectional within level)."""
    lv = torch.tensor(ncm_level_ids(levels), device=device)
    return lv[None, :] <= lv[:, None]


class ConnectomeMind(nn.Module):
    def __init__(self, plan, vocab, latent, codes, config: MindConfig, levels=LEVELS):
        super().__init__()
        self.config = config
        self.vocab, self.latent, self.codes = vocab, latent, codes
        self.levels = tuple(levels)
        self.ncm_cols = sum(self.levels)
        self.plan_sizes = list(plan.size)
        self.living = config.network == "connectome" and config.living
        if config.network == "transformer":
            from .dense import DenseHop
            self.kinds = config.width
            self.head_dim = config.width // config.heads
            self.hops = nn.ModuleList(DenseHop(config.width, config.heads, config.hops) for _ in range(config.hops))
            self.bodies = nn.ModuleDict()
            inner = list(range(config.width))
            mbon = list(range(config.width))
        else:
            self.kinds = plan.size[BRAIN]
            self.head_dim = config.d_attn // config.heads
            use_human = config.human_geometry and HUMAN_OUT.exists()
            self.using_human_geometry = use_human
            if use_human:
                hg = load_human_geometry("brain", config.field_modes)
                field = hg["field"] if config.ephaptic else None
                # Scale relative human regional population counts into the biophysical noise range
                hc = np.maximum(hg["human_cells"].astype(np.float64), 1.0)
                cells = np.sqrt(hc / np.median(hc)) * 20.0
                syn_prior = hg["syn_prior"]
                region_groups = cortical_region_groups(plan, config.cortical_rank) if config.cortical_rank > 0 else None
                self.register_buffer("pos_3d", torch.tensor(hg["pos_m"], dtype=torch.float32))
                self.geo_proj = nn.Linear(3, 1, bias=False)
                nn.init.zeros_(self.geo_proj.weight)
            else:
                field = brain_field(config.field_modes) if config.ephaptic else None
                cells = np.array([plan.names[g].neurons for g in plan.of_part[BRAIN]]) if plan.names is not None else None
                syn_prior = None
                region_groups = None
                self.pos_3d = None
                self.geo_proj = None
            if self.living:
                self.hops = nn.ModuleList(
                    BrainHop(plan, config.rank, config.heads, config.d_attn, config.hops, field, cells,
                             syn_prior=syn_prior, region_groups=region_groups)
                    for _ in range(config.hops)
                )
            else:
                self.hops = nn.ModuleList(
                    StaticHop(plan, config.rank, config.heads, config.d_attn, config.hops,
                              syn_prior=syn_prior, region_groups=region_groups)
                    for _ in range(config.hops)
                )
            self.bodies = nn.ModuleDict({str(h): MushroomBody(plan, config.pattern, seed=1000 + h) for h in config.pattern_hops})
            inner = plan.kinds_of(BRAIN, [INNER])
            mbon = plan.mushroom_body()["mbon"]
        self.register_buffer("inner", torch.tensor(inner, dtype=torch.long))
        self.register_buffer("mbon", torch.tensor(mbon, dtype=torch.long))
        # Input embeddings (properly scaled so initial membrane potential is well-conditioned!)
        self.word = nn.Embedding(vocab, config.entry)
        nn.init.normal_(self.word.weight, std=0.02)
        self.thought_in = nn.Linear(latent, config.entry)
        nn.init.normal_(self.thought_in.weight, std=0.02)
        nn.init.zeros_(self.thought_in.bias)
        self.level_embed = nn.Embedding(len(self.levels), config.entry)
        nn.init.normal_(self.level_embed.weight, std=0.02)
        self.slot_embed = nn.Embedding(self.ncm_cols, config.entry)
        nn.init.normal_(self.slot_embed.weight, std=0.02)
        self.cand_pos_embed = nn.Embedding(LENGTH, config.entry)
        nn.init.normal_(self.cand_pos_embed.weight, std=0.02)
        # Project entry -> brain INNER kinds (unit-variance scaled)
        self.enter = nn.Linear(config.entry, len(self.inner), bias=False)
        nn.init.normal_(self.enter.weight, std=1.0 / math.sqrt(config.entry))
        self.in_norm = nn.LayerNorm(config.entry)
        # Final readout normalization and heads
        self.final_gain = nn.Parameter(torch.ones(self.kinds))
        self.final_bias = nn.Parameter(torch.zeros(self.kinds))
        self.read = nn.Linear(self.kinds, config.read, bias=False)
        nn.init.normal_(self.read.weight, std=1.0 / math.sqrt(self.kinds))
        self.read_norm = nn.LayerNorm(config.read)
        self.to_codes = nn.ModuleList(nn.Linear(config.read, codes) for _ in self.levels)
        for head in self.to_codes:
            nn.init.normal_(head.weight, std=0.02)
            nn.init.zeros_(head.bias)
        self.to_pieces = nn.Linear(config.read, vocab, bias=False)
        if config.tie_embeddings and config.read == config.entry:
            self.to_pieces.weight = self.word.weight
        else:
            nn.init.normal_(self.to_pieces.weight, std=0.02)
        # MBON salience valence head: combines mean, peak approach (max), and aversive spike (min)
        # across the 24-token thought so single-token errors aren't diluted 24x.
        m_dim = 3 * len(mbon)
        self.valence = nn.Sequential(
            nn.LayerNorm(m_dim),
            nn.Linear(m_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.normal_(self.valence[1].weight, std=0.05)
        nn.init.zeros_(self.valence[1].bias)
        nn.init.normal_(self.valence[3].weight, std=0.05)
        nn.init.zeros_(self.valence[3].bias)
        self._rot_cache = {}
        self.body = None
        if self.living and config.embodied:
            from .body import Embodiment
            self.body = Embodiment(plan, config, config.entry, self.kinds)

    def _rot(self, max_pos, device):
        key = str(device)
        if key not in self._rot_cache or self._rot_cache[key][0].shape[0] < max_pos:
            self._rot_cache[key] = rotary_table(max(max_pos, 1024), self.head_dim, device)
        return self._rot_cache[key]

    def _body(self, h):
        return self.bodies[str(h)] if str(h) in self.bodies else None

    def _enter_brain(self, entry_vec):
        """Map [..., entry] -> initial membrane depolarization [..., kinds] on INNER cell kinds,
        plus learned 3D human cranial coordinate encoding when human geometry is active."""
        e = self.enter(self.in_norm(entry_vec))
        if len(self.inner) == self.kinds:
            x = e
        else:
            x = e.new_zeros(*e.shape[:-1], self.kinds)
            x = x.index_copy(-1, self.inner, e)
        if getattr(self, "geo_proj", None) is not None:
            x = x + self.geo_proj(self.pos_3d.to(x.dtype)).squeeze(-1)
        return x

    def final_rates(self, v):
        """Readout firing rates from the last hop's membrane potentials (non-saturated)."""
        norm = v * torch.rsqrt(v.float().pow(2).mean(-1, keepdim=True) + 1e-5).to(v.dtype)
        return F.gelu(norm * self.final_gain.to(v.dtype) + self.final_bias.to(v.dtype))

    def compile_hops(self, mode="default"):
        """Compile each brain hop's sequence forward with torch.compile(dynamic=True).
        Leaves `clean_state_dict()` 100% compatible with uncompiled checkpoints."""
        import torch._dynamo
        torch._dynamo.config.cache_size_limit = max(32, torch._dynamo.config.cache_size_limit)
        self._compiled_hops = [torch.compile(h, dynamic=True, mode=mode) for h in self.hops]
        return self

    def clean_state_dict(self):
        """State dict with any torch.compile `_orig_mod.` prefixes stripped for portable checkpoints."""
        return {k.replace("._orig_mod.", "."): v for k, v in self.state_dict().items()}

    def _run_hops(self, x, cos, sin, attn_mask=None, is_causal=False, threshold=256, held=1.0,
                  kv_prefixes=None, return_kvs=False, loosen=0.0, generator=None, record=None, noisy=None):
        """Run all hops on initial depolarization x [B, L, kinds] (Hop 0 is immediately active!)."""
        if noisy is None:
            noisy = self.training
        state = {
            "held": torch.as_tensor(float(held), device=x.device),
            "noisy": noisy,
            "loosen": loosen,
            "generator": generator,
            "record": record,
        }
        thresh_t = torch.as_tensor(threshold, device=x.device)
        use_compiled = getattr(self, "_compiled_hops", None) is not None and record is None and generator is None
        runners = self._compiled_hops if use_compiled else self.hops
        kvs = [] if return_kvs else None
        for h, runner in enumerate(runners):
            pre = kv_prefixes[h] if kv_prefixes is not None else None
            body = self._body(h)
            if self.config.checkpoint and self.training:
                res = checkpoint(
                    runner, x, cos, sin, attn_mask, is_causal, thresh_t, body, state, pre, return_kvs,
                    use_reentrant=False,
                )
                if return_kvs:
                    x, kv = res
                    kvs.append(kv)
                else:
                    x = res
            else:
                res = runner(x, cos, sin, attn_mask, is_causal, thresh_t, body, state, pre, return_kvs)
                if return_kvs:
                    x, kv = res
                    kvs.append(kv)
                else:
                    x = res
        return (x, kvs) if return_kvs else x

    # --- 1. Causal Token Context Stream ---

    def forward_tokens(self, tokens, language=1.0, held=1.0, return_kvs=False, noisy=None):
        """tokens [B, L] -> next-token logits [B, L, vocab] (and optional per-hop KV caches)."""
        b, l = tokens.shape
        x = self._enter_brain(self.word(tokens))
        cos_t, sin_t = self._rot(l, tokens.device)
        cos, sin = cos_t[:l], sin_t[:l]
        threshold = share_threshold(language)
        if return_kvs:
            x, kvs = self._run_hops(x, cos, sin, is_causal=True, threshold=threshold, held=held,
                                    return_kvs=True, noisy=noisy)
        else:
            x = self._run_hops(x, cos, sin, is_causal=True, threshold=threshold, held=held,
                               return_kvs=False, noisy=noisy)
            kvs = None
        h = self.read_norm(self.read(self.final_rates(x)))
        logits = self.to_pieces(h)
        return (logits, kvs) if return_kvs else logits

    # --- 2. True Block-Causal NCM Concept Stream (arXiv:2610.14162) ---

    def concept_inputs(self, so_far, levels=None):
        """Build initial brain depolarization for NCM concept columns.
        so_far: list of [B, LENGTH, latent] cumulative latents for each level in `levels` (all if None).
        -> x [B, sum(n_k), kinds], local_positions [sum(n_k)]."""
        if levels is None:
            levels = list(range(len(self.levels)))
        dev = so_far[0].device
        parts = []
        slot_offsets = []
        at = 0
        for n in self.levels:
            slot_offsets.append(at)
            at += n
        all_local = ncm_local_positions(self.levels)
        local_pos = []
        for s, lv in zip(so_far, levels):
            n = self.levels[lv]
            pooled = shrink(s, n)                                                   # [B, n, latent]
            slot_ids = torch.arange(slot_offsets[lv], slot_offsets[lv] + n, device=dev)
            lv_id = torch.full((n,), lv, dtype=torch.long, device=dev)
            emb = self.thought_in(pooled) + self.level_embed(lv_id)[None] + self.slot_embed(slot_ids)[None]
            parts.append(emb)
            local_pos.extend(all_local[slot_offsets[lv]:slot_offsets[lv] + n])
        return self._enter_brain(torch.cat(parts, dim=1)), torch.tensor(local_pos, dtype=torch.long, device=dev)

    def forward_concepts(self, ctx_kvs, thought_idx, so_far, language=1.0, held=1.0,
                         loosen=0.0, generator=None, record=None, noisy=None):
        """Parallel block-causal NCM forward over all 8 concept levels for a thought starting at
        token index `thought_idx * LENGTH`.
        ctx_kvs: per-hop (k, v) [B, H, L_ctx, D] of prefix context (at least `thought_idx * LENGTH` long).
        so_far: list of 8 tensors [B, LENGTH, latent] (cumulative latents from levels < k).
        -> list of 8 logit tensors [B, n_k, codes]."""
        prefix_len = thought_idx * LENGTH
        dev = so_far[0].device
        x, local_pos = self.concept_inputs(so_far)                                  # [B, 60, kinds]
        abs_pos = prefix_len + local_pos
        cos_t, sin_t = self._rot(prefix_len + LENGTH + 1, dev)
        cos, sin = cos_t[abs_pos], sin_t[abs_pos]
        # Prefix KV slice strictly before this thought (zero future leakage)
        pre = [(k[:, :, :prefix_len], v[:, :, :prefix_len]) for k, v in ctx_kvs]
        # True arXiv:2610.14162 block-causal mask: [60, prefix_len + 60]
        bc = ncm_block_causal_mask(self.levels, dev)                                # [60, 60]
        if prefix_len > 0:
            mask = torch.cat([torch.ones(self.ncm_cols, prefix_len, dtype=torch.bool, device=dev), bc], dim=1)
        else:
            mask = bc
        threshold = share_threshold(language)
        x = self._run_hops(x, cos, sin, attn_mask=mask, is_causal=False, threshold=threshold,
                           held=held, kv_prefixes=pre, return_kvs=False, loosen=loosen,
                           generator=generator, record=record, noisy=noisy)
        h = self.read_norm(self.read(self.final_rates(x)))
        outs, at = [], 0
        for lv, n in enumerate(self.levels):
            outs.append(self.to_codes[lv](h[:, at:at + n]))
            at += n
        return outs

    @torch.no_grad()
    def remember(self, context_tokens, language=1.0, held=1.0):
        """Encode prefix context tokens [B, L_ctx] once into compact per-hop KV caches."""
        _, kvs = self.forward_tokens(context_tokens, language=language, held=held, return_kvs=True, noisy=False)
        return kvs

    @torch.no_grad()
    def think_level(self, kv_cache, prefix_len, level, so_far_level, language=1.0, held=1.0,
                    loosen=0.0, generator=None, record=None):
        """Single NCM inference step for `level` (0..len(levels)-1) with KV-cached coarser levels.
        Mathematically equivalent to `forward_concepts`!
        -> logits [B, n_level, codes], updated kv_cache."""
        dev = so_far_level.device
        x, local_pos = self.concept_inputs([so_far_level], levels=[level])          # [B, n_lv, kinds]
        abs_pos = prefix_len + local_pos
        cos_t, sin_t = self._rot(prefix_len + LENGTH + 1, dev)
        cos, sin = cos_t[abs_pos], sin_t[abs_pos]
        threshold = share_threshold(language)
        # Attends to all cached prefix + coarser levels + bidirectionally within this level (all True!)
        x, new_kvs = self._run_hops(x, cos, sin, attn_mask=None, is_causal=False, threshold=threshold,
                                    held=held, kv_prefixes=kv_cache, return_kvs=True, loosen=loosen,
                                    generator=generator, record=record, noisy=generator is not None)
        h = self.read_norm(self.read(self.final_rates(x)))
        logits = self.to_codes[level](h)
        updated = [(torch.cat([k0, k1], dim=2), torch.cat([v0, v1], dim=2)) for (k0, v0), (k1, v1) in zip(kv_cache, new_kvs)]
        return logits, updated

    # --- 3. Mushroom Body Rationale (Valence over Candidate Thoughts) ---

    def judge_candidates(self, ctx_kvs, prefix_len, cand_tokens, cand_latent, language=1.0, held=1.0, noisy=None):
        """Score candidate thoughts [B, LENGTH] + their NCM latent [B, LENGTH, latent] against
        prefix context `ctx_kvs[:, :, :prefix_len]`. Returns scalar MBON valence [B]."""
        dev = cand_tokens.device
        pos_ids = torch.arange(LENGTH, device=dev)
        emb = self.word(cand_tokens) + self.thought_in(cand_latent) + self.cand_pos_embed(pos_ids)[None]
        x = self._enter_brain(emb)                                                  # [B, 24, kinds]
        abs_pos = prefix_len + pos_ids
        cos_t, sin_t = self._rot(prefix_len + LENGTH + 1, dev)
        cos, sin = cos_t[abs_pos], sin_t[abs_pos]
        pre = [(k[:, :, :prefix_len], v[:, :, :prefix_len]) for k, v in ctx_kvs]
        threshold = share_threshold(language)
        x = self._run_hops(x, cos, sin, attn_mask=None, is_causal=False, threshold=threshold,
                           held=held, kv_prefixes=pre, return_kvs=False, noisy=noisy)
        rates = self.final_rates(x)                                                 # [B, 24, kinds]
        m = rates[..., self.mbon]                                                   # [B, 24, n_mbon]
        pooled = torch.cat([m.mean(dim=1), m.amax(dim=1), m.amin(dim=1)], dim=-1)   # [B, 3 * n_mbon]
        return self.valence(pooled).squeeze(-1)                                     # [B]

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        synapses = sum(h.within.raw.numel() + h.tuning.raw.numel() for h in self.hops if hasattr(h, "within"))
        pattern = sum(p.numel() for b in self.bodies.values() for p in b.parameters())
        body = sum(p.numel() for p in self.body.parameters()) if self.body is not None else 0
        return {"total": total, "plan_synapses": synapses, "pattern": pattern, "body": body,
                "outside_pattern": total - pattern}
