"""The pattern synapse set: recognising patterns and telling them apart, for creativity and
rationale, grown on the fly's mushroom body (KC -> APL -> DAN-gated MBON -> downstream targets).

Biologically faithful wiring:
  - Kenyon cells (KCs): `density` x the fly's 4,064 KCs (default 2x = 8,128 cells), each of one
    of the 15 FlyEM KC types in biological proportions, reaching `claws` signed claws onto the
    245 projection input kinds that type receives synapses from.
  - APL: exact k-WTA global inhibition so only the strongest `winners` share (5%) of a person's
    held KCs fire per column.
  - MBON compartments & DAN gating: firing KCs project into MBON compartments (compact, fast,
    biologically faithful to the ~37 MBON types rather than an unbiological 65k x 1.3k dense
    matrix), gated compartment-by-compartment by the 27 dopamine (PAM/PPL1/PPL2) cell kinds,
    and then routed to the MBON kinds and their 1,298 downstream target kinds in the connectome.
"""
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import kernels
from .plan import BRAIN, QUIETS


@dataclass
class PatternSynapses:
    """A person's pattern synapse set (every limit is read by the machinery)."""
    density: float = 2.0       # Kenyon cells grown, times the fly's 4,064 (2x = 8,128 KCs)
    claws: int = 6             # claws on each Kenyon cell
    winners: float = 0.05      # share of a column's held cells that fire (APL)
    cells: float = 1.0         # share of the grown cells this person holds (0.05..1)
    creativity: float = 0.5    # 0..1: APL loosening when imagining
    rationale: int = 5         # candidate thoughts weighed by valence
    compartments: int = 128    # MBON compartment width (DAN-gated bottleneck to MBON targets)

    def to_dict(self):
        return asdict(self)


def pattern_synapses_of(deviations_learning=0.0, deviations_creativity=0.0, deviations_reasoning=0.0, density=2.0):
    cells = float(np.clip(0.45 + 0.16 * deviations_learning, 0.05, 1.0))
    creativity = float(1.0 / (1.0 + math.exp(-1.1 * deviations_creativity)))
    rationale = int(np.clip(round(5.0 + 1.2 * deviations_reasoning), 2, 12))
    return PatternSynapses(density=density, cells=cells, creativity=creativity, rationale=rationale)


def fly_kenyon_cells(plan):
    mb = plan.mushroom_body()
    members = plan.of_part[BRAIN]
    counts = np.array([plan.names[members[k]].neurons for k in mb["kc"]], dtype=np.int64)
    return int(counts.sum()), mb["kc"], counts


class MushroomBody(nn.Module):
    """Biologically factored Mushroom Body: projection inputs -> KCs (claws) -> APL k-WTA
    -> DAN-gated MBON compartments -> MBONs & downstream target kinds."""

    def __init__(self, plan, synapses: PatternSynapses, seed=1234):
        super().__init__()
        rng = np.random.default_rng(seed)
        mb = plan.mushroom_body()
        members = plan.of_part[BRAIN]
        fly, kc_kinds, kc_neurons = fly_kenyon_cells(plan)
        n = int(round(synapses.density * fly))
        self.cells, self.claws, self.winners = n, synapses.claws, synapses.winners
        self.compartments = getattr(synapses, "compartments", 128)
        # Distribute KC types proportionally across every prefix share of cells.
        share = kc_neurons / kc_neurons.sum()
        types = np.zeros(n, np.int64)
        quota = np.zeros(len(kc_kinds))
        for i in range(n):
            quota += share
            t = int(np.argmax(quota))
            quota[t] -= 1.0
            types[i] = t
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
            nc = len(cells_of)
            if nc == 0:
                continue
            # Vectorized weighted sampling without replacement (Gumbel-top-k trick):
            # ~200x faster than looping rng.choice at high dendrite densities (16x-64x)!
            log_p = np.log(np.maximum(p, 1e-30))
            u_g = rng.uniform(1e-7, 1.0 - 1e-7, size=(nc, len(srcs)))
            keys = log_p[None, :] - np.log(-np.log(u_g))
            if k < len(srcs):
                pick_idx = np.argpartition(keys, -k, axis=1)[:, -k:]
            else:
                pick_idx = np.broadcast_to(np.arange(len(srcs)), (nc, len(srcs)))
            picked = srcs[pick_idx]
            if k < synapses.claws:
                rem = synapses.claws - k
                p_in = mb["input_weight"] / mb["input_weight"].sum()
                log_pin = np.log(np.maximum(p_in, 1e-30))
                u_e = rng.uniform(1e-7, 1.0 - 1e-7, size=(nc, len(inputs)))
                ekeys = log_pin[None, :] - np.log(-np.log(u_e))
                epick = np.argpartition(ekeys, -rem, axis=1)[:, -rem:]
                claw_kind[cells_of] = np.concatenate([picked, inputs[epick]], axis=1)
            else:
                claw_kind[cells_of] = picked
        effect = plan.effect[members[claw_kind]]
        claw_sign[:] = np.where(effect == QUIETS, -1.0, 1.0)
        claw_input = np.vectorize(input_pos.get)(claw_kind)
        self.register_buffer("inputs", torch.tensor(inputs, dtype=torch.long))
        self.register_buffer("claw_index", torch.tensor(np.stack([claw_input.reshape(-1), np.repeat(np.arange(n), synapses.claws)]), dtype=torch.long))
        self.register_buffer("claw_inp", torch.tensor(claw_input, dtype=torch.int32), persistent=False)
        self.register_buffer("claw_sign", torch.tensor(claw_sign.reshape(-1)))
        self.register_buffer("cell_type", torch.tensor(types, dtype=torch.long))
        self.claw_raw = nn.Parameter(torch.zeros(n * synapses.claws))
        self.kc_bias = nn.Parameter(torch.zeros(n))
        self.n_inputs = len(inputs)
        # MBON compartments -> MBONs and their downstream targets.
        out = np.union1d(mb["mbon"], mb["mbon_targets"])
        self.register_buffer("outputs", torch.tensor(out, dtype=torch.long))
        self.register_buffer("mbon", torch.tensor(mb["mbon"], dtype=torch.long))
        self.register_buffer("dan", torch.tensor(mb["dan"], dtype=torch.long))
        self.kc_to_mbon = nn.Parameter(torch.randn(n, self.compartments) * (0.5 / math.sqrt(max(1.0, synapses.winners * n))))
        self.mbon_to_out = nn.Linear(self.compartments, len(out), bias=False)
        nn.init.normal_(self.mbon_to_out.weight, std=0.02 / math.sqrt(self.compartments))
        self.dan_gate = nn.Linear(len(mb["dan"]), self.compartments, bias=False)
        nn.init.zeros_(self.dan_gate.weight)
        self.n_outputs = len(out)

    def claw_matrix(self, dtype):
        strength = self.claw_sign * torch.exp(self.claw_raw) / math.sqrt(self.claws)
        dense = torch.zeros(self.n_inputs, self.cells, device=strength.device, dtype=strength.dtype)
        dense = dense.index_put((self.claw_index[0], self.claw_index[1]), strength, accumulate=True)
        return dense.to(dtype)

    def fire(self, near, held=1.0, loosen=0.0, generator=None):
        """Sparse Kenyon cell firing under APL exact k-WTA inhibition."""
        x = near[..., self.inputs]
        drive = x @ self.claw_matrix(x.dtype) + self.kc_bias.to(x.dtype)
        held = torch.as_tensor(held, device=drive.device, dtype=torch.float32)
        n_held = (held * self.cells).round().clamp(1, self.cells)
        holds = torch.arange(self.cells, device=drive.device) < n_held
        if loosen > 0.0:
            u = torch.rand(drive.shape, device=drive.device, generator=generator).clamp_(1e-6, 1 - 1e-6)
            spread = drive.detach().float().std(-1, keepdim=True).to(drive.dtype)
            drive = drive + (loosen * spread) * (-torch.log(-torch.log(u))).to(drive.dtype)
        drive = torch.where(holds, drive, torch.full_like(drive, -3.0e4))
        k_max = max(1, int(round(self.winners * self.cells)))
        k = (self.winners * n_held).round().clamp(1, k_max).long()
        if drive.is_cuda:
            level = kernels.apl_level(drive.detach(), k.reshape(1))
        else:
            top = torch.topk(drive.detach(), k_max + 1, dim=-1).values
            level = top.index_select(-1, k.reshape(1))
        return F.relu(drive - level) * holds

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        # Keep non-persistent claw_inp [cells, claws] synced with loaded claw_index
        self.claw_inp.copy_(self.claw_index[0].reshape(self.cells, self.claws).to(torch.int32))

    def claw_weights(self):
        return (self.claw_sign * torch.exp(self.claw_raw) / math.sqrt(self.claws)).reshape(self.cells, self.claws)

    def forward(self, near, state=None):
        """KC firing -> DAN-gated MBON compartments -> MBON & target kinds current [B, T, kinds]."""
        state = state or {}
        held = state.get("held", 1.0)
        loosen = float(state.get("loosen", 0.0))
        record = state.get("record")
        generator = state.get("generator")
        if near.is_cuda and record is None and generator is None:
            lead = near.shape[:-1]
            x = near[..., self.inputs].reshape(-1, self.n_inputs)
            held_f = float(held.item()) if isinstance(held, torch.Tensor) else float(held)
            n_held = max(1, min(self.cells, int(round(held_f * self.cells))))
            k = max(1, min(self.cells, int(round(self.winners * n_held))))
            comp = kernels.sparse_mushroom_body(
                x, self.claw_inp, self.claw_weights(), self.kc_bias,
                self.kc_to_mbon.to(x.dtype), n_held, k, loosen,
            ).reshape(*lead, self.compartments)
        else:
            fired = self.fire(near, held, loosen, generator)
            if record is not None:
                record.append(fired.detach())
            comp = fired @ self.kc_to_mbon.to(fired.dtype)
        gate = 1.0 + torch.tanh(self.dan_gate(near[..., self.dan].to(self.dan_gate.weight.dtype))).to(comp.dtype)
        out = self.mbon_to_out(F.silu(comp * gate))
        current = near.new_zeros(near.shape)
        return current.index_copy(-1, self.outputs, out.to(near.dtype))

    def active_synapses(self, held=1.0):
        n_held = max(1, int(round(held * self.cells)))
        k = max(1, int(round(self.winners * n_held)))
        return n_held * self.claws + k * self.compartments + self.compartments * self.n_outputs
