"""The Embodied Connectome as a mind of a corpus: the brain's columns on the fly's plan,
predicting the next thought a level of concepts at a time, with the pattern synapse set grown
in its mushroom body.

A stretch of the corpus is a run of thoughts of 24 word pieces. Its columns (each a state of the
brain's 7,410 kinds of nerve cell):

  memory   each thought but the last, as its codes add up to (the codec's latent) taken in at
           12 places, as the game's mind takes in the thoughts before; a thought's memory
           columns see those of the thoughts up to it, never later ones (a memory is laid down
           when its thought is had);
  groups   for each thought after the first, the moment of thinking it: the word pieces of the
           thought just before, one column a piece, as words are heard; and for each level of
           the thought, a column for each of its parts: 1, 2, 3, 4, 6, 8 and 12 for the codec's
           seven levels of concepts, and 24 for its word pieces. A group sees the memory of the
           thoughts before its own; inside it the heard pieces see one another, and a level's
           columns see the heard pieces and their own level.

Thinking (ec/codec.py): a level's columns take in what the levels before add up to (the thought
so far) and give out that level's codes, all at once. Taught every group of a stretch at once
(each level given the true levels before it), so a stretch of 17 thoughts teaches 16 of them;
run a level at a time, the memory worked once and kept (`remember`, `think`).

Words, memories and thoughts have no sense cells: they come in at the brain's own cells of inner
state, as in the game. Which column each is, is told to every kind.

Rationale is read from the finest level's columns' output cells (MBON kinds): with a whole
candidate thought in mind, how well it fits (taught on true thoughts and near misses, which come
in as more groups of the stretch). Creativity is the mushroom body's loosened APL when imagining
(ec/pattern.py).
"""
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .codec import LENGTH, LEVELS, THOUGHT_LEVELS, shrink
from .connectome import BrainHop, StaticHop, share_threshold
from .geometry import brain_field
from .pattern import MushroomBody, PatternSynapses
from .plan import BRAIN, INNER

MEMORY_PLACES = 12
GROUP = LENGTH + sum(THOUGHT_LEVELS)        # columns of a moment: heard pieces and every level (84)
PIECES = len(LEVELS)                        # the level that is the word pieces


@dataclass
class MindConfig:
    thoughts: int = 17               # thoughts in a stretch: 16 memories at most before a thought
    hops: int = 6
    rank: int = 192
    heads: int = 4
    entry: int = 256
    read: int = 512
    pattern_hops: tuple = (2, 4)     # hops whose columns have a mushroom body (empty: none)
    pattern: PatternSynapses = field(default_factory=PatternSynapses)
    checkpoint: bool = True
    memory_pieces: bool = True       # each remembered thought keeps its 24 pieces as columns beside its 12 places of concepts
    spoken: bool = True              # the pieces are spoken one by one (each sees those before it, never the thought's codes): the
                                     # text's probability is theirs alone; the levels of codes are the mind's thinking, taught beside
    living: bool = True              # the membrane (ec/biophysics.py); False: the static hops
    embodied: bool = True            # eyes, body and senses, taught from Ragnavoxel's lessons (ec/body.py)
    ephaptic: bool = True            # the extracellular field between kinds (ec/geometry.py)
    field_modes: int = 256
    network: str = "connectome"      # or "transformer": the control (ec/dense.py), columns of `width`
    width: int = 1024

    def to_dict(self):
        d = dict(self.__dict__)
        d["pattern"] = self.pattern.to_dict()
        d["pattern_hops"] = list(self.pattern_hops)
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d)
        d["pattern"] = PatternSynapses(**d["pattern"])
        d["pattern_hops"] = tuple(d["pattern_hops"])
        if "memory_pieces" not in d:
            d["memory_pieces"] = False
        if "spoken" not in d:
            # (a mind made when the pieces were given from the thought's codes)
            d["spoken"] = False
        if "living" not in d:
            # (a mind made before its cells lived: the static hops, no body, no field)
            d.update(living=False, embodied=False, ephaptic=False)
        return MindConfig(**d)


def group_roles():
    """The level of each column of a group: -1 for the heard pieces, then each level's."""
    return [-1] * LENGTH + [lv for lv, n in enumerate(THOUGHT_LEVELS) for _ in range(n)]


def level_columns(levels):
    """Places within a group of the heard pieces and the columns of `levels`."""
    roles = group_roles()
    return [i for i, r in enumerate(roles) if r == -1 or r in levels]


class Masks:
    """Who may look at whom. The parts that depend only on the shapes (memory to memory, within
    the groups) are made once for each shape; a group's sight of memory depends on which thought
    it stands for, which changes from lesson to lesson (near misses stand in for any thought), so
    that part is made each call, small and on the card."""

    def __init__(self, spoken=False, per_thought=MEMORY_PLACES):
        self._cache = {}
        self.spoken = spoken
        self.per_thought = per_thought

    def get(self, device, memories, groups_at, levels=None):
        """memories: thoughts in memory; groups_at: for each group, how many of those thoughts it
        may see; levels: the levels whose columns the groups have (None: all)."""
        groups_at = list(groups_at)
        key = (str(device), memories, len(groups_at), None if levels is None else tuple(levels))
        if key not in self._cache:
            r = memories * self.per_thought
            thought_of = torch.arange(r) // self.per_thought
            mm = thought_of[None, :] <= thought_of[:, None]
            roles = torch.tensor(group_roles())
            if levels is not None:
                roles = roles[torch.tensor(level_columns(levels))]
            heard = roles < 0
            gg = heard[None, :] | ((roles[None, :] == roles[:, None]) & ~heard[:, None])
            gg &= ~(heard[:, None] & ~heard[None, :])
            if self.spoken:
                # a spoken piece's column sees the pieces before it (its own column holds the one before it), not those after
                said = roles == PIECES
                place = torch.arange(len(roles))
                gg &= ~(said[:, None] & said[None, :] & (place[None, :] > place[:, None]))
            self._cache[key] = {"mm": _blocked(mm).to(device), "gg": _blocked(gg).to(device),
                                "thought_of": thought_of.to(device)}
        made = self._cache[key]
        at = torch.tensor(groups_at, dtype=torch.long).to(device, non_blocking=True)
        gm = _blocked(made["thought_of"][None, :] < at[:, None])
        return {"mm": made["mm"], "gm": gm, "gg": made["gg"]}


def _blocked(ok):
    """A boolean sight matrix as an additive attention mask: 0 where one may look, -inf elsewhere."""
    return torch.zeros(ok.shape, device=ok.device).masked_fill(~ok, float("-inf"))


class ConnectomeMind(nn.Module):
    def __init__(self, plan, vocab, latent, codes, config: MindConfig):
        super().__init__()
        self.config = config
        self.vocab, self.latent, self.codes = vocab, latent, codes
        self.per_thought = MEMORY_PLACES + (LENGTH if config.memory_pieces else 0)
        self.masks = Masks(config.spoken, self.per_thought)
        self.plan_sizes = list(plan.size)
        self.living = config.network == "connectome" and config.living
        if config.network == "transformer":
            from .dense import DenseHop
            self.kinds = config.width
            self.hops = nn.ModuleList(DenseHop(config.width, config.heads, config.hops) for _ in range(config.hops))
            self.bodies = nn.ModuleDict()
            inner = list(range(config.width))
            mbon = list(range(config.width))
        else:
            self.kinds = plan.size[BRAIN]
            field = brain_field(config.field_modes) if config.ephaptic else None
            cells = np.array([plan.names[g].neurons for g in plan.of_part[BRAIN]]) if plan.names is not None else None
            if self.living:
                self.hops = nn.ModuleList(BrainHop(plan, config.rank, config.heads, field, cells) for _ in range(config.hops))
            else:
                self.hops = nn.ModuleList(StaticHop(plan, config.rank, config.heads) for _ in range(config.hops))
            self.bodies = nn.ModuleDict({str(h): MushroomBody(plan, config.pattern, seed=1000 + h) for h in config.pattern_hops})
            inner = plan.kinds_of(BRAIN, [INNER])
            mbon = plan.mushroom_body()["mbon"]
        self.final_gain = nn.Parameter(torch.ones(self.kinds))
        self.final_bias = nn.Parameter(torch.zeros(self.kinds))
        self.register_buffer("inner", torch.tensor(inner, dtype=torch.long))
        self.register_buffer("mbon", torch.tensor(mbon, dtype=torch.long))
        self.word = nn.Embedding(vocab, config.entry)
        self.thought_in = nn.Linear(latent, config.entry)
        self.enter = nn.Linear(config.entry, len(self.inner), bias=False)
        memories = config.thoughts - 1
        self.memory_when = nn.Parameter(torch.randn(memories, config.entry) * 0.02)
        self.memory_place = nn.Parameter(torch.randn(MEMORY_PLACES, config.entry) * 0.02)
        if config.memory_pieces:
            self.memory_word_place = nn.Parameter(torch.randn(LENGTH, config.entry) * 0.02)
        self.group_when = nn.Parameter(torch.randn(config.thoughts, config.entry) * 0.02)
        self.group_role = nn.Parameter(torch.randn(GROUP, config.entry) * 0.02)
        self.tell = nn.Linear(config.entry, self.kinds, bias=False)
        self.read = nn.Linear(self.kinds, config.read, bias=False)
        self.to_codes = nn.ModuleList(nn.Linear(config.read, codes) for _ in LEVELS)
        self.to_pieces = nn.Linear(config.read, vocab)
        self.valence = nn.Linear(len(mbon), 1)
        nn.init.normal_(self.enter.weight, std=1.0 / math.sqrt(config.entry))
        nn.init.normal_(self.tell.weight, std=0.5 / math.sqrt(config.entry))
        self.body = None
        if self.living and config.embodied:
            from .body import Embodiment
            self.body = Embodiment(plan, config, config.entry, self.kinds)

    # --- first states ---

    def _columns(self, entering, which):
        e = self.enter(entering)
        x = e.new_zeros(*e.shape[:-1], self.kinds).index_copy(-1, self.inner, e)
        return x + self.tell(which).to(x.dtype)

    def memory_start(self, memory, pieces=None):
        """memory [B, M, LENGTH, latent] (the thoughts as their codes add up to); pieces
        [B, M, LENGTH] (the thoughts' own pieces, when the memory keeps them) -> [B, M*per_thought,
        kinds]: each thought's 12 places of concepts, then its 24 pieces."""
        b, m = memory.shape[:2]
        places = shrink(memory.reshape(b * m, LENGTH, self.latent), MEMORY_PLACES).reshape(b, m * MEMORY_PLACES, self.latent)
        return self.memory_columns(self.thought_in(places), pieces, self.memory_when[:m])

    def memory_columns(self, concepts, pieces, when):
        """concepts [B, M*12, entry] (what enters each place), pieces [B, M, LENGTH] or None,
        when [M, entry] (each remembered thought's own) -> the memory columns [B, M*per_thought,
        kinds], a thought's places and then its pieces."""
        b = concepts.shape[0]
        m = when.shape[0]
        x = self._columns(concepts, (when[:, None, :] + self.memory_place[None, :, :]).reshape(m * MEMORY_PLACES, -1))
        if not self.config.memory_pieces:
            return x
        words = self._columns(self.word(pieces).reshape(b, m * LENGTH, -1), (when[:, None, :] + self.memory_word_place[None, :, :]).reshape(m * LENGTH, -1))
        return torch.cat([x.view(b, m, MEMORY_PLACES, -1), words.view(b, m, LENGTH, -1)], 2).reshape(b, m * self.per_thought, -1)

    def group_start(self, heard, so_far, when, levels=None, spoken=None):
        """heard [B, T, LENGTH] pieces; so_far: for each level in `levels` (all if None)
        [B, T, LENGTH, latent], what the levels before it add up to; when [T]: each group's
        place in the stretch; spoken [B, T, LENGTH]: the thought's own pieces, when the mind
        speaks them one by one (the pieces' column j is given piece j - 1, the first the last
        heard) -> [B, T, G, kinds]."""
        levels = list(range(len(THOUGHT_LEVELS))) if levels is None else list(levels)
        b, t = heard.shape[:2]
        parts = [self.word(heard)]
        for s, lv in zip(so_far, levels):
            if lv == PIECES and self.config.spoken:
                parts.append(self.word(torch.cat([heard[..., -1:], spoken[..., :-1]], -1)))
                continue
            parts.append(self.thought_in(shrink(s.reshape(b * t, LENGTH, self.latent), THOUGHT_LEVELS[lv]).reshape(b, t, THOUGHT_LEVELS[lv], self.latent)))
        entering = torch.cat(parts, 2)
        cols = torch.tensor(level_columns(levels), device=heard.device)
        which = self.group_when[when][:, None, :] + self.group_role[cols][None, :, :]
        return self._columns(entering, which)

    def final(self, x):
        if self.living:
            # The columns' firing at the last step.
            return self.hops[-1].rates(x)
        norm = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype)
        return F.gelu(norm * self.final_gain + self.final_bias)

    def outputs(self, rates, levels):
        """Rates of groups' columns [B, T, G', N] (heard pieces first, then `levels`) -> each
        level's scores [B, T, n, codes or vocab] and the valence [B, T] (when the pieces' level
        is among them)."""
        h = rates[:, :, LENGTH:]
        hidden = F.gelu(self.read(h))
        out, at = [], 0
        valence = None
        for lv in levels:
            n = THOUGHT_LEVELS[lv]
            part = hidden[:, :, at:at + n]
            out.append(self.to_codes[lv](part) if lv < PIECES else self.to_pieces(part))
            if lv == PIECES and not self.config.spoken:
                valence = self.valence(h[:, :, at:at + n][..., self.mbon]).mean(2).squeeze(-1)
            at += n
        if self.config.spoken:
            # (the valence of the whole thought, its codes and its pieces: every level's columns)
            valence = self.valence(h[..., self.mbon]).mean(2).squeeze(-1)
        return out, valence

    def _body(self, h):
        return self.bodies[str(h)] if str(h) in self.bodies else None

    # --- taught: a whole stretch at once ---

    def forward(self, memory, heard, so_far, when, language=1.0, held=1.0, spoken=None, memory_pieces=None):
        """memory [B, M, LENGTH, latent]; heard [B, T, LENGTH]; so_far: for each of the eight
        levels [B, T, LENGTH, latent]; when [T] (the thought each group thinks, 1..M: it sees the
        memories before it). -> each level's scores, and the valence of each group's thought."""
        x_mem = self.memory_start(memory, memory_pieces)
        x_grp = self.group_start(heard, so_far, when, spoken=spoken)
        masks = self.masks.get(x_grp.device, memory.shape[1], when.tolist())
        # (as tensors: a compiled hop serves every person's synapse set without being made again)
        threshold = torch.tensor(share_threshold(language), device=x_grp.device)
        state = {"held": torch.tensor(float(held), device=x_grp.device)}
        if self.living:
            # The words' and thoughts' input currents drive the columns from rest.
            state.update(drive_mem=x_mem, drive_grp=x_grp, noisy=self.training)
            x_mem, x_grp = torch.zeros_like(x_mem), torch.zeros_like(x_grp)
        for h, hop in enumerate(self.hops):
            if self.config.checkpoint and self.training:
                x_mem, x_grp = checkpoint(hop, x_mem, x_grp, masks, threshold, self._body(h), state, use_reentrant=False)
            else:
                x_mem, x_grp = hop(x_mem, x_grp, masks, threshold, self._body(h), state)
        return self.outputs(self.final(x_grp), list(range(len(THOUGHT_LEVELS))))

    # --- run: the memory once, then a thought a level at a time ---

    @torch.no_grad()
    def remember(self, memory, language=1.0, held=1.0, pieces=None):
        """The memory columns worked through every hop: their rates at each hop."""
        x = self.memory_start(memory, pieces)
        masks = self.masks.get(x.device, memory.shape[1], [memory.shape[1]])
        threshold = share_threshold(language)
        state = {"held": held}
        if self.living:
            state.update(drive_mem=x, noisy=False)
            x = torch.zeros_like(x)
        kept = []
        for h, hop in enumerate(self.hops):
            x, r = hop.memory_only(x, masks, threshold, self._body(h), state)
            kept.append(r)
        return kept

    @torch.no_grad()
    def think(self, kept, heard, so_far, levels, language=1.0, held=1.0, loosen=0.0, generator=None, record=None, spoken=None):
        """One group (the next thought) with the memory kept by `remember`: heard [B, LENGTH];
        so_far for each of `levels` [B, LENGTH, latent]. -> scores of those levels, valence."""
        places = kept[0].shape[1] if torch.is_tensor(kept[0]) else kept[0][0].shape[2]     # (the control keeps keys and values)
        memories = places // self.per_thought
        when = torch.tensor([memories], device=heard.device)
        x = self.group_start(heard[:, None], [None if s is None else s[:, None] for s in so_far], when, levels, None if spoken is None else spoken[:, None])
        masks = self.masks.get(x.device, memories, [memories], levels)
        threshold = share_threshold(language)
        state = {"held": held, "loosen": loosen, "generator": generator, "record": record}
        if self.living:
            # (imagining, the channels' noise is in the membrane as in life; scoring, its mean path)
            state.update(drive_grp=x, noisy=generator is not None)
            x = torch.zeros_like(x)
        for h, hop in enumerate(self.hops):
            _, x = hop(None, x, masks, threshold, self._body(h), state, r_mem=kept[h])
        out, valence = self.outputs(self.final(x), list(levels))
        return [o[:, 0] for o in out], (valence[:, 0] if valence is not None else None)

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        synapses = sum(h.within.raw.numel() + h.tuning.raw.numel() for h in self.hops if hasattr(h, "within"))
        pattern = sum(p.numel() for b in self.bodies.values() for p in b.parameters())
        return {"total": total, "plan_synapses": synapses, "pattern": pattern, "outside_pattern": total - pattern}
