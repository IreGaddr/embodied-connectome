"""The pattern synapse set: recognising patterns and telling them apart, for creativity and
rationale, grown on the fly's mushroom body.

The fly learns in one place. Some two thousand Kenyon cells a side each reach a few claws (six or
seven) onto the fibres of projection cells that bring what is smelt and seen; a Kenyon cell fires
only when several of its claws are driven together, so it answers a conjunction, a pattern. One
cell, APL, takes in every Kenyon cell's output and quiets them all back: whatever the input, only
the strongest twentieth or so fire. That is discrimination: two moments that share most of their
input still fire different few cells (pattern separation), and the same moment always fires the
same ones (recognition). The output cells (MBON), each the readout of one compartment of the
Kenyon cells' fibres, say how good or bad the moment is, and dopamine cells (PAM, PPL1, PPL2)
set how much each compartment's synapses speak and learn.

Here the mushroom body of every brain column is grown at a chosen density of the fly's own:

  Kenyon cells   `density` times the fly's (its Kenyon cell neurons, summed over the 15 KC types
                 of the male CNS), each of one KC type in the fly's proportions, each with
                 `claws` claws on distinct kinds drawn from the kinds that type takes input from
                 in the plan, weighted by their synapses onto it. A claw's strength is learnt; its
                 sign is the sending kind's transmitter's.
  APL            the cells of a column fire only if they are among the `winners` share of the
                 cells the person holds: the threshold is the next cell's drive, so what fires is
                 exactly that many cells, each by how far it clears it.
  MBON           each Kenyon cell has a synapse onto each output kind: the MBON kinds and the
                 kinds they speak to in the plan. What fired is written there and goes on through
                 the plan's own connections at the next hop.
  DAN            the dopamine kinds' rates in the column turn each output compartment's gain up
                 or down (learnt, starting at none).

The synapse set (PatternSynapses) is plain data, like the game's MindSynapses: how many cells a
person holds of the grown ones (cells are trained with shares drawn along the bell curve, so the
first share of them always works on its own, and a larger share holds every smaller one's),
density, claws, winners, creativity and rationale. At density far beyond the fly's the set is a
superhuman one: more cells, each a narrower pattern; training and running cost go with the cells
that fire, not the cells there are.

Creativity and rationale (ec/mind.py's imagine and judge use them):

  rationale   the output cells' readout of a column is a valence: with a candidate thought held
              in mind, how well it fits what came before. The mind is taught it on true thoughts
              and on near misses (another's thought, the true one with its finer concepts
              swapped, the true words with a few changed): discrimination.
  creativity  imagining with APL's grip loosened: noise in what the Kenyon cells are driven by
              before the winners are chosen, so cells that would have lost fire, the patterns
              past the obvious ones. Each such candidate is weighed by rationale, and is taken
              over the conventional one only when its valence is better by a margin that shrinks
              as creativity grows: a rule broken on purpose, for what the reasoning sees it wins.
"""
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import kernels

from .plan import BRAIN, EXCITES, QUIETS


@dataclass
class PatternSynapses:
    """A person's pattern synapse set (every limit is one the machinery reads)."""
    density: float = 16.0      # Kenyon cells grown, times the fly's
    claws: int = 6             # claws on each Kenyon cell
    winners: float = 0.05      # share of a column's held cells that fire (APL)
    cells: float = 1.0         # share of the grown cells this person holds (0.05..1)
    creativity: float = 0.5    # 0..1: how far APL's grip is loosened when imagining, how many breaches are kept in view
    rationale: int = 5         # candidate thoughts weighed by valence before one is taken

    def to_dict(self):
        return asdict(self)


def pattern_synapses_of(deviations_learning=0.0, deviations_creativity=0.0, deviations_reasoning=0.0, density=16.0):
    """The pattern set of an intellect (deviations from the mean of people), on the game's own
    rules (Intellect.cpp: synapsesOf's cells, creativity and span)."""
    cells = float(np.clip(0.45 + 0.16 * deviations_learning, 0.05, 1.0))
    creativity = float(1.0 / (1.0 + math.exp(-1.1 * deviations_creativity)))
    rationale = int(np.clip(round(5.0 + 1.2 * deviations_reasoning), 2, 12))
    return PatternSynapses(density=density, cells=cells, creativity=creativity, rationale=rationale)


def fly_kenyon_cells(plan):
    """The fly's Kenyon cell neurons, and its KC kinds with their neuron counts."""
    mb = plan.mushroom_body()
    members = plan.of_part[BRAIN]
    counts = np.array([plan.names[members[k]].neurons for k in mb["kc"]], dtype=np.int64)
    return int(counts.sum()), mb["kc"], counts


class MushroomBody(nn.Module):
    """The mushroom body of every brain column at one hop."""

    def __init__(self, plan, synapses: PatternSynapses, seed=1234):
        super().__init__()
        rng = np.random.default_rng(seed)
        mb = plan.mushroom_body()
        members = plan.of_part[BRAIN]
        fly, kc_kinds, kc_neurons = fly_kenyon_cells(plan)
        n = int(round(synapses.density * fly))
        self.cells, self.claws, self.winners = n, synapses.claws, synapses.winners
        # Each cell's KC type, in the fly's proportions, laid so that every first share of the
        # cells has the types in those proportions too.
        share = kc_neurons / kc_neurons.sum()
        types = np.zeros(n, np.int64)
        quota = np.zeros(len(kc_kinds))
        for i in range(n):
            quota += share
            t = int(np.argmax(quota))
            quota[t] -= 1.0
            types[i] = t
        # The kinds each KC type hears from (brain kinds with connections onto it, not KCs).
        kc_global = members[kc_kinds]
        is_kc = np.zeros(plan.kinds, bool)
        is_kc[kc_global] = True
        inputs = mb["inputs"]
        input_pos = {int(k): i for i, k in enumerate(inputs)}
        claw_kind = np.zeros((n, synapses.claws), np.int64)
        claw_sign = np.zeros((n, synapses.claws), np.float32)
        for t, g in enumerate(kc_global):
            into = (plan.dst == g) & (plan.part[plan.src] == BRAIN) & ~is_kc[plan.src]
            srcs, w = plan.local[plan.src[into]], plan.synapses[into]
            if len(srcs) == 0:
                srcs, w = inputs, mb["input_weight"]
            p = w / w.sum()
            k = min(synapses.claws, len(srcs))
            cells_of = np.nonzero(types == t)[0]
            for c in cells_of:
                pick = rng.choice(len(srcs), size=k, replace=False, p=p)
                if k < synapses.claws:
                    extra = rng.choice(len(inputs), size=synapses.claws - k, replace=False, p=mb["input_weight"] / mb["input_weight"].sum())
                    kinds = np.concatenate([srcs[pick], inputs[extra]])
                else:
                    kinds = srcs[pick]
                claw_kind[c] = kinds
        effect = plan.effect[members[claw_kind]]
        claw_sign[:] = np.where(effect == QUIETS, -1.0, 1.0)   # (excitatory and unknown inputs drive)
        claw_input = np.vectorize(input_pos.get)(claw_kind)
        self.register_buffer("inputs", torch.tensor(inputs, dtype=torch.long))
        self.register_buffer("claw_index", torch.tensor(np.stack([claw_input.reshape(-1), np.repeat(np.arange(n), synapses.claws)]), dtype=torch.long))
        self.register_buffer("claw_sign", torch.tensor(claw_sign.reshape(-1)))
        self.register_buffer("cell_type", torch.tensor(types, dtype=torch.long))
        self.claw_raw = nn.Parameter(torch.zeros(n * synapses.claws))
        self.kc_bias = nn.Parameter(torch.zeros(n))
        self.n_inputs = len(inputs)
        # The output kinds: the MBON kinds and the kinds they reach.
        out = np.union1d(mb["mbon"], mb["mbon_targets"])
        self.register_buffer("outputs", torch.tensor(out, dtype=torch.long))
        self.register_buffer("mbon", torch.tensor(mb["mbon"], dtype=torch.long))
        self.register_buffer("dan", torch.tensor(mb["dan"], dtype=torch.long))
        self.value = nn.Parameter(torch.randn(n, len(out)) * (0.02 / math.sqrt(max(1.0, synapses.winners * n))))
        self.dan_gate = nn.Linear(len(mb["dan"]), len(out), bias=False)
        nn.init.zeros_(self.dan_gate.weight)
        self.n_outputs = len(out)

    def claw_matrix(self, dtype):
        """[inputs, cells]: each claw's strength (sign from its sending kind)."""
        strength = self.claw_sign * torch.exp(self.claw_raw) / math.sqrt(self.claws)
        dense = torch.zeros(self.n_inputs, self.cells, device=strength.device, dtype=strength.dtype)
        dense = dense.index_put((self.claw_index[0], self.claw_index[1]), strength, accumulate=True)
        return dense.to(dtype)

    def fire(self, near, held=1.0, loosen=0.0, generator=None):
        """Which Kenyon cells fire and how strongly. near [B, T, kinds] -> [B, T, cells] (sparse:
        `winners` of the held cells nonzero in every column). `held` may be a number or a 0-d
        tensor (so a compiled hop serves every person without being made again)."""
        x = near[..., self.inputs]
        drive = x @ self.claw_matrix(x.dtype) + self.kc_bias.to(x.dtype)
        held = torch.as_tensor(held, device=drive.device, dtype=torch.float32)
        n_held = (held * self.cells).round().clamp(1, self.cells)
        holds = torch.arange(self.cells, device=drive.device) < n_held
        if loosen > 0.0:
            # APL's grip loosened: noise in the drive before the winners are chosen.
            u = torch.rand(drive.shape, device=drive.device, generator=generator).clamp_(1e-6, 1 - 1e-6)
            spread = drive.detach().float().std(-1, keepdim=True).to(drive.dtype)
            drive = drive + (loosen * spread) * (-torch.log(-torch.log(u))).to(drive.dtype)
        drive = torch.where(holds, drive, torch.full_like(drive, -3.0e4))
        k_max = max(1, int(round(self.winners * self.cells)))
        k = (self.winners * n_held).round().clamp(1, k_max).long()
        if drive.is_cuda:
            # APL: the next cell's drive, found by counting (ec/kernels.py), exact as topk.
            level = kernels.apl_level(drive.detach(), k.reshape(1))
        else:
            top = torch.topk(drive.detach(), k_max + 1, dim=-1).values
            level = top.index_select(-1, k.reshape(1))
        return F.relu(drive - level) * holds

    def forward(self, near, state=None):
        """What the Kenyon cells write into the column's output kinds: [B, T, kinds]."""
        state = state or {}
        fired = self.fire(near, state.get("held", 1.0), state.get("loosen", 0.0), state.get("generator"))
        if state.get("record") is not None:
            state["record"].append(fired.detach())
        out = fired @ self.value.to(fired.dtype)
        gate = 1.0 + torch.tanh(self.dan_gate(near[..., self.dan].to(self.dan_gate.weight.dtype))).to(out.dtype)
        out = out * gate
        current = near.new_zeros(near.shape)
        return current.index_copy(-1, self.outputs, out.to(near.dtype))

    def active_synapses(self, held=1.0):
        """Synapses in use for one column at one hop: every held cell's claws (all are read) and
        the output synapses of those that fire."""
        n_held = max(1, int(round(held * self.cells)))
        k = max(1, int(round(self.winners * n_held)))
        return n_held * self.claws + k * self.n_outputs
