"""The brain's network on the fly's plan: the Embodied Connectome's synaptic hops.

This is the network of LostVale's mind (tools/mind/mind.py: Synapses, Looking, Hop) for the
brain's columns. A column's state is one number for each of the brain's 7,410 kinds of nerve
cell. A hop is one synaptic step: each kind's rate goes by the plan's own connections (510,609
inside the brain, each a learnt strength whose sign is its sending kind's transmitter's: the
amines tune the gain of what they reach instead of driving it) to the kinds it speaks to in its
column; columns gather from one another by a few learnt heads of attention, each head with its
own share of each kind's output, and what is gathered goes through the same synapses; a low-rank
path beside them stands for the plan's weak connections (pairs of fewer than ten synapses).

The synapse set's language share is here as in the game: every connection has a rank among
those its receiving kind gets (most synapses first, 0..255) and a person of share s thinks
through those of rank below s x 256.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import kernels
from .biophysics import Membrane
from .plan import BRAIN, EXCITES, QUIETS, TUNES


class _Hop(torch.autograd.Function):
    """rates [M, sources] through a sparse matrix (targets x sources, entries `values` at
    `index`) -> [M, targets], worked as half-precision dense products. The dense matrix is
    filled from the plan's entries each call; entries not in the plan never exist and only the
    plan's entries' gradients are read back. Each factor is scaled into half precision's range."""

    @staticmethod
    def forward(ctx, rates, values, index, shape):
        values = values.float()
        w_scale = values.detach().abs().max().clamp_min(1e-20)
        x_scale = rates.detach().float().abs().max().clamp_min(1e-20)
        dense = torch.zeros(shape, device=rates.device, dtype=torch.float16)
        dense[index[0], index[1]] = (values.detach() / w_scale).half()
        x = (rates.detach().float() / x_scale).half()
        ctx.save_for_backward(index, values)
        ctx.shape, ctx.x, ctx.w_scale, ctx.x_scale, ctx.kind = shape, x, w_scale, x_scale, rates.dtype
        return ((x @ dense.t()).float() * (w_scale * x_scale)).to(rates.dtype)

    @staticmethod
    def backward(ctx, grad):
        index, values = ctx.saved_tensors
        grad = grad.float()
        g_scale = grad.abs().max().clamp_min(1e-30)
        g = (grad / g_scale).half()
        grad_rates = grad_values = None
        if ctx.needs_input_grad[0]:
            dense = torch.zeros(ctx.shape, device=grad.device, dtype=torch.float16)
            dense[index[0], index[1]] = (values.detach() / ctx.w_scale).half()
            grad_rates = ((g @ dense).float() * (g_scale * ctx.w_scale)).to(ctx.kind)
            del dense
        if ctx.needs_input_grad[1]:
            m = max(g.shape[0], 1)
            grad_values = ((g.t() / m) @ ctx.x)[index[0], index[1]].float() * (g_scale * ctx.x_scale * m)
        ctx.x = None
        return grad_rates, grad_values, None, None


class Synapses(nn.Module):
    """The plan's connections inside the brain: a sparse matrix whose entries' signs are fixed by
    the sending kinds' transmitters (`tunes`: only the amines' connections, from them alone)."""

    def __init__(self, plan, tunes, source=BRAIN, target=BRAIN, senders=None):
        """The connections from `source`'s kinds to `target`'s (the brain's own by default);
        `senders`: the sending kinds (places in the source part) whose rates are given, when not
        all of them are (the amines for tuning, the projection cells between parts)."""
        super().__init__()
        src, dst, syn = plan.edges(source, target, tunes)
        cols = plan.local[src]
        self.senders = None
        n_src = plan.size[source]
        if tunes and senders is None:
            senders = np.unique(cols)
        if senders is not None:
            senders = np.asarray(senders, dtype=np.int64)
            renumber = np.full(plan.size[source], -1, np.int64)
            renumber[senders] = np.arange(len(senders))
            keep = renumber[cols] >= 0
            src, dst, syn, cols = src[keep], dst[keep], syn[keep], renumber[cols[keep]]
            n_src = len(senders)
            self.register_buffer("sender_index", torch.tensor(senders, dtype=torch.long))
            self.senders = len(senders)
        rows = plan.local[dst]
        order = np.lexsort((cols, rows))
        rows, cols, src, dst, syn = rows[order], cols[order], src[order], dst[order], syn[order]
        self.shape = (plan.size[target], n_src)
        self.register_buffer("index", torch.tensor(np.stack([rows, cols]), dtype=torch.long))
        effect = plan.effect[src]
        sign = np.where(effect == EXCITES, 1.0, np.where(effect == QUIETS, -1.0, 0.0))
        self.register_buffer("sign", torch.tensor(sign, dtype=torch.float32))
        share = syn / np.maximum(plan.total_in[dst], 1.0)
        start = np.where(sign != 0.0, share, 0.0) if not tunes else 0.0 * share
        self.register_buffer("start", torch.tensor(start, dtype=torch.float32))
        self.raw = nn.Parameter(torch.zeros(len(syn)))
        rank = np.zeros(len(syn), np.int64)
        if len(syn):
            by_strength = np.lexsort((cols, -syn, rows))
            sorted_rows = rows[by_strength]
            first = np.concatenate([[0], np.nonzero(np.diff(sorted_rows))[0] + 1])
            counts = np.diff(np.concatenate([first, [len(syn)]]))
            place = np.arange(len(syn)) - np.repeat(first, counts)
            rank[by_strength] = (place * 256) // np.repeat(counts, counts)
        self.register_buffer("rank", torch.tensor(rank, dtype=torch.int16), persistent=False)
        self.connections = len(syn)
        # The connections as the sparse kernels take them (ec/kernels.py), by receiving kind and
        # by sending kind.
        csr = kernels.csr_of(self.index, self.shape[0], self.shape[1])
        for name, t in zip(("rowptr", "cols", "t_rowptr", "t_cols", "t_order", "rows"), csr):
            self.register_buffer(name, t, persistent=False)
        self.dense = False          # (True: the dense half-precision product, the kernels' reference)

    def values(self, threshold=256):
        """The strengths; with a threshold (a number or a 0-d tensor) below 256, only those of
        rank under it are there."""
        v = torch.where(self.sign != 0.0, self.sign * self.start * torch.exp(self.raw), self.raw)
        if isinstance(threshold, torch.Tensor):
            return v * (self.rank < threshold)
        return v if threshold >= 256 else v * (self.rank < threshold)

    def held(self, threshold=256):
        """How many connections a person of that threshold thinks through."""
        return self.connections if threshold >= 256 else int((self.rank < threshold).sum())

    def _through(self, rates, values):
        lead = rates.shape[:-1]
        n = rates.shape[-1]
        if self.senders is not None and n != self.senders:
            rates = rates[..., self.sender_index]
            n = self.senders
        flat = rates.reshape(-1, n)
        if self.dense or not flat.is_cuda:
            out = _Hop.apply(flat, values, self.index, self.shape)
        else:
            out = kernels.synapses(flat, values, self.rowptr, self.cols, self.t_rowptr, self.t_cols, self.t_order, self.rows, self.shape[0])
        return out.reshape(*lead, self.shape[0])

    def forward(self, rates, threshold=256):
        """The signed sum (the tuning's gain, or a drive): rates [..., sources] -> [..., targets]."""
        return self._through(rates, self.values(threshold))

    def conductances(self, rates, threshold=256):
        """The synaptic conductances the rates open: the excitatory connections' and the quieting
        ones' apart (a kind of unknown transmitter counts with whichever its strength's sign says).
        rates [..., sources] -> (g_excite, g_quiet) [..., targets], both >= 0."""
        v = self.values(threshold)
        return self._through(rates, F.relu(v)), self._through(rates, F.relu(-v))


def share_threshold(share):
    """The rank a connection must be under for a person of that language share to have it
    (the engine's rule, Mind.hpp's shareThreshold)."""
    return max(1, min(256, int(share * 256.0 + 0.5)))


class Looking(nn.Module):
    """How columns attend to one another: which columns, by a few heads' questions and answers;
    and each head's share of each sending kind (some cells' fibres stay in their column, others
    spread).

    The columns come in two sets (ec/mind.py's layout): memory columns, which look only at
    memory columns, and groups of columns (the heard pieces and the thought of one moment), each
    of which looks at the memory columns it may and at its own group's columns. Scores are made
    for those pairs alone; what is gathered is each head's attention over the sending rates,
    weighted by that head's share of each kind."""

    def __init__(self, kinds, heads=4, width=32):
        super().__init__()
        self.heads, self.width = heads, width
        self.ask = nn.Linear(kinds, heads * width, bias=False)
        self.answer = nn.Linear(kinds, heads * width, bias=False)
        nn.init.normal_(self.ask.weight, std=0.02)
        nn.init.normal_(self.answer.weight, std=0.02)
        self.share = nn.Parameter(torch.full((heads, kinds), 1.0 / heads))

    def _split(self, linear, r):
        b, t, _ = r.shape
        return linear(r).view(b, t, self.heads, self.width).transpose(1, 2)    # [B, H, T, w]

    def forward(self, r_mem, r_grp, masks, look_memory=True):
        """r_mem [B, R, N] memory rates; r_grp [B, T, G, N] the groups' rates.
        masks: "mm" [R, R], "gm" [T, R] (each group's sight of the memory), "gg" [G, G]
        (within a group), each 0 or -inf. -> what the memory columns gather [B, R, N] (None
        unless look_memory) and what the groups' columns gather [B, T, G, N]."""
        b, t, g, n = r_grp.shape
        scale = 1.0 / math.sqrt(self.width)
        share = self.share.to(r_grp.dtype)
        k_mem = self._split(self.answer, r_mem) if r_mem.shape[1] else None
        out_mem = None
        if look_memory and r_mem.shape[1]:
            q_mem = self._split(self.ask, r_mem)
            a = torch.softmax(q_mem @ k_mem.transpose(-1, -2) * scale + masks["mm"], dim=-1)   # [B, H, R, R]
            out_mem = None
            for h in range(self.heads):
                part = (a[:, h] @ r_mem) * share[h]
                out_mem = part if out_mem is None else out_mem + part
        flat = r_grp.reshape(b, t * g, n)
        q = self._split(self.ask, flat).reshape(b, self.heads, t, g, self.width)
        k = self._split(self.answer, flat).reshape(b, self.heads, t, g, self.width)
        own = q @ k.transpose(-1, -2) * scale + masks["gg"]                                     # [B, H, T, G, G]
        if k_mem is not None:
            seen = torch.einsum("bhtgw,bhrw->bhtgr", q, k_mem) * scale + masks["gm"][None, None, :, None, :]
            a = torch.softmax(torch.cat([seen, own], -1), dim=-1)
            a_mem, a_own = a[..., : r_mem.shape[1]], a[..., r_mem.shape[1]:]
        else:
            a_mem, a_own = None, torch.softmax(own, dim=-1)
        out_grp = None
        for h in range(self.heads):
            part = a_own[:, h] @ r_grp                                                          # [B, T, G, N]
            if a_mem is not None:
                part = part + (a_mem[:, h].reshape(b, t * g, -1) @ r_mem).reshape(b, t, g, n)
            part = part * share[h]
            out_grp = part if out_grp is None else out_grp + part
        return out_mem, out_grp


class BrainHop(nn.Module):
    """One step of the brain's columns: the membrane physics (ec/biophysics.py) driven through
    the plan's synapses.

    A column's state is its kinds' membrane potentials. Each hop the kinds fire by their
    potentials; the columns gather one another's firing (Looking); the firing near a column opens
    its synapses' conductances, excitatory and quieting, their gain turned by the amines; the
    weak connections' path, the mushroom body (when the hop has one) and the column's input
    current (state["drive_mem"], state["drive_grp"]: what the words, thoughts and senses put in)
    are currents; and the membrane is integrated over the step with the field of its neighbours'
    currents."""

    def __init__(self, plan, rank=192, heads=4, field=None, cells=None, part=BRAIN):
        super().__init__()
        n = plan.size[part]
        self.part = part
        self.within = Synapses(plan, False, part, part)
        self.tuning = Synapses(plan, True, part, part)
        self.look = Looking(n, heads=heads)
        self.squeeze = nn.Linear(n, rank, bias=False)
        self.spread = nn.Linear(rank, n, bias=False)
        nn.init.normal_(self.squeeze.weight, std=1.0 / math.sqrt(n))
        nn.init.zeros_(self.spread.weight)
        if cells is None:
            cells = np.ones(n)
        self.membrane = Membrane(n, cells, field)

    def rates(self, v):
        return self.membrane.rates(v)

    def currents(self, near, threshold, pattern, pattern_state):
        """What the gathered firing does to a column: its synaptic conductances (excitatory,
        quieting; the amines' gain on both) and the currents of the weak connections and the
        mushroom body."""
        g_excite, g_quiet = self.within.conductances(near, threshold)
        gain = 1.0 + torch.tanh(self.tuning(near))
        current = self.spread(F.gelu(self.squeeze(near)))
        if pattern is not None:
            current = current + pattern(near, pattern_state)
        return g_excite * gain, g_quiet * gain, current

    def integrate(self, v, near, drive, threshold, pattern, pattern_state, extra=None):
        """`extra`: conductances (excitatory, quieting) from other parts' columns (the senses'
        projection cells into the brain), or None."""
        g_excite, g_quiet, current = self.currents(near, threshold, pattern, pattern_state)
        if extra is not None:
            g_excite = g_excite + extra[0]
            g_quiet = g_quiet + extra[1]
        noisy = bool(pattern_state.get("noisy", False)) if pattern_state else False
        gen = pattern_state.get("generator") if pattern_state else None
        return self.membrane.step(v, g_excite, g_quiet, current + drive, noisy, gen)

    def forward(self, x_mem, x_grp, masks, threshold=256, pattern=None, pattern_state=None, r_mem=None):
        """x_mem [B, R, N] membrane potentials (None: the memory was worked before and `r_mem`
        are its rates at this hop), x_grp [B, T, G, N] -> the next potentials of both (x_mem None
        when not given). The columns' input currents are pattern_state["drive_mem"] and
        ["drive_grp"]."""
        b, t, g, n = x_grp.shape
        live = x_mem is not None
        if live:
            r_mem = self.rates(x_mem)
        r_grp = self.rates(x_grp)
        look_mem, look_grp = self.look(r_mem, r_grp, masks, look_memory=live)
        near_grp = (r_grp + look_grp).reshape(b, t * g, n)
        drive_grp = pattern_state["drive_grp"].reshape(b, t * g, n)
        extra = pattern_state.get("extra_grp")
        if extra is not None:
            extra = tuple(e.reshape(b, t * g, n) for e in extra)
        if live and x_mem.shape[1]:
            r = x_mem.shape[1]
            near = torch.cat([r_mem + look_mem, near_grp], 1)
            v = torch.cat([x_mem, x_grp.reshape(b, t * g, n)], 1)
            drive = torch.cat([pattern_state["drive_mem"], drive_grp], 1)
            if extra is not None:
                zero = x_mem.new_zeros(x_mem.shape)
                extra = tuple(torch.cat([zero, e.to(zero.dtype)], 1) for e in extra)
            v = self.integrate(v, near, drive, threshold, pattern, pattern_state, extra)
            return v[:, :r], v[:, r:].reshape(b, t, g, n)
        v = self.integrate(x_grp.reshape(b, t * g, n), near_grp, drive_grp, threshold, pattern, pattern_state, extra)
        return x_mem, v.reshape(b, t, g, n)

    def memory_only(self, x_mem, masks, threshold=256, pattern=None, pattern_state=None):
        """The hop for the memory columns alone (they never look at the groups). -> the next
        potentials, and the rates the groups read at this hop."""
        r_mem = self.rates(x_mem)
        q = self.look._split(self.look.ask, r_mem)
        k = self.look._split(self.look.answer, r_mem)
        a = torch.softmax(q @ k.transpose(-1, -2) * (1.0 / math.sqrt(self.look.width)) + masks["mm"], dim=-1)
        share = self.look.share.to(r_mem.dtype)
        gathered = sum((a[:, h] @ r_mem) * share[h] for h in range(self.look.heads))
        v = self.integrate(x_mem, r_mem + gathered, pattern_state["drive_mem"], threshold, pattern, pattern_state)
        return v, r_mem


class StaticHop(nn.Module):
    """One synaptic hop of the brain's columns without the membrane: rates a normalised GELU of a
    residual state (the Embodied Connectome before its cells were made to live; kept for the
    ablation and for the runs made with it)."""

    def __init__(self, plan, rank=192, heads=4):
        super().__init__()
        n = plan.size[BRAIN]
        self.gain = nn.Parameter(torch.ones(n))
        self.bias = nn.Parameter(torch.zeros(n))
        self.within = Synapses(plan, False)
        self.tuning = Synapses(plan, True)
        self.look = Looking(n, heads=heads)
        self.squeeze = nn.Linear(n, rank, bias=False)
        self.spread = nn.Linear(rank, n, bias=False)
        nn.init.normal_(self.squeeze.weight, std=1.0 / math.sqrt(n))
        nn.init.zeros_(self.spread.weight)

    def rates(self, x):
        norm = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype)
        return F.gelu(norm * self.gain + self.bias)

    def current(self, near, threshold, pattern, pattern_state):
        """What flows into columns from their own gathered rates: the plan's synapses, the weak
        connections' low-rank path, the mushroom body, all turned by the amines."""
        c = self.within(near, threshold) + self.spread(F.gelu(self.squeeze(near)))
        if pattern is not None:
            c = c + pattern(near, pattern_state)
        return c * (1.0 + torch.tanh(self.tuning(near)))

    def forward(self, x_mem, x_grp, masks, threshold=256, pattern=None, pattern_state=None, r_mem=None):
        """x_mem [B, R, N] (None: the memory was worked before and `r_mem` are its rates at
        this hop), x_grp [B, T, G, N] -> the next states of both (x_mem None when not given)."""
        b, t, g, n = x_grp.shape
        live = x_mem is not None
        if live:
            r_mem = self.rates(x_mem)
        r_grp = self.rates(x_grp)
        look_mem, look_grp = self.look(r_mem, r_grp, masks, look_memory=live)
        near_grp = (r_grp + look_grp).reshape(b, t * g, n)
        if live and x_mem.shape[1]:
            near = torch.cat([r_mem + look_mem, near_grp], 1)
            c = self.current(near, threshold, pattern, pattern_state)
            r = x_mem.shape[1]
            return x_mem + c[:, :r], x_grp + c[:, r:].reshape(b, t, g, n)
        c = self.current(near_grp, threshold, pattern, pattern_state)
        return x_mem, x_grp + c.reshape(b, t, g, n)

    def memory_only(self, x_mem, masks, threshold=256, pattern=None, pattern_state=None):
        """The hop for the memory columns alone (they never look at the groups)."""
        r_mem = self.rates(x_mem)
        q = self.look._split(self.look.ask, r_mem)
        k = self.look._split(self.look.answer, r_mem)
        a = torch.softmax(q @ k.transpose(-1, -2) * (1.0 / math.sqrt(self.look.width)) + masks["mm"], dim=-1)
        share = self.look.share.to(r_mem.dtype)
        gathered = sum((a[:, h] @ r_mem) * share[h] for h in range(self.look.heads))
        return x_mem + self.current(r_mem + gathered, threshold, pattern, pattern_state), r_mem
