"""The brain's network on the fly's plan: the Embodied Connectome's synaptic hops.

Each column holds the membrane potential of the FlyEM brain's 7,410 cell kinds. A living hop:
  1. Computes homeostatically normalized firing rates r = Membrane.rates(v).
  2. Routes long-range inter-column communication via AxonalAttention: projects r onto axonal
     projection bundles (Q, K, V with RoPE + fused FlashAttention) and delivers the gathered
     axonal drive onto target column dendrites (W_O).
  3. Runs local within-column synaptic transmission through the exact FlyEM sparse excitatory
     and inhibitory conductance synapses (Dale's law signs, language-share rank pruning, and
     aminergic neuromodulatory gain tuning).
  4. Adds the weak-connection / dendritic SwiGLU nonlinear pathway and (on pattern hops) the
     Mushroom Body (Kenyon cells -> APL k-WTA -> DAN-gated MBONs).
  5. Integrates the membrane ODE via exact exponential Euler with FlyEM 3D ephaptic coupling
     and population-scaled ion-channel noise.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import kernels
from .biophysics import Membrane
from .plan import BRAIN, EXCITES, QUIETS


class _Hop(torch.autograd.Function):
    """Dense half-precision reference for sparse synapse products (CPU / kernel testing)."""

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
    """FlyEM connectome sparse synapses with Dale's law signs, human regional synapse prior,
    and language-share rank pruning."""

    def __init__(self, plan, tunes, source=BRAIN, target=BRAIN, senders=None, syn_prior=None):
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
        if syn_prior is not None and not tunes:
            share = share * np.asarray(syn_prior, dtype=np.float64)[rows]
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
        csr = kernels.csr_of(self.index, self.shape[0], self.shape[1])
        for name, t in zip(("rowptr", "cols", "t_rowptr", "t_cols", "t_order", "rows"), csr):
            self.register_buffer(name, t, persistent=False)
        self.dense = False

    def values(self, threshold=256):
        v = torch.where(self.sign != 0.0, self.sign * self.start * torch.exp(self.raw.clamp(-8.0, 4.0)), self.raw)
        if isinstance(threshold, torch.Tensor):
            return v * (self.rank < threshold)
        return v if threshold >= 256 else v * (self.rank < threshold)

    def held(self, threshold=256):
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
        return self._through(rates, self.values(threshold))

    def conductances(self, rates, threshold=256):
        v = self.values(threshold)
        lead = rates.shape[:-1]
        n = rates.shape[-1]
        if self.senders is not None and n != self.senders:
            rates = rates[..., self.sender_index]
            n = self.senders
        flat = rates.reshape(-1, n)
        if self.dense or not flat.is_cuda:
            ge = _Hop.apply(flat, F.relu(v), self.index, self.shape)
            gi = _Hop.apply(flat, F.relu(-v), self.index, self.shape)
        else:
            ge, gi = kernels.synapses_ei(
                flat, v, self.rowptr, self.cols, self.t_rowptr, self.t_cols, self.t_order, self.rows, self.shape[0]
            )
        return ge.reshape(*lead, self.shape[0]), gi.reshape(*lead, self.shape[0])


def share_threshold(share):
    return max(1, min(256, int(share * 256.0 + 0.5)))


def rotary_table(max_pos, head_dim, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_pos, device=device).float()
    f = torch.outer(t, inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    """x: [B, H, L, D], cos/sin: [L, D/2] or [1, 1, L, D/2]."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    if c.ndim == 2:
        c, s = c[None, None], s[None, None]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class AxonalAttention(nn.Module):
    """Long-range inter-column communication via white-matter axonal projection bundles:
    pyramidal projection neurons pool local column activity into an axonal bundle (`in_proj`),
    apply QK-Norm + RoPE + fused FlashAttention across columns, and project back onto target
    column dendrites (`out`). Factoring `in_proj` (kinds -> d_attn) halves parameter/FLOP cost
    at wide `d_attn` (e.g. 768 / 12 heads) while matching mammalian white-matter anatomy."""

    def __init__(self, kinds, d_attn=768, heads=12, depth=10):
        super().__init__()
        assert d_attn % heads == 0
        self.kinds = kinds
        self.d_attn = d_attn
        self.heads = heads
        self.head_dim = d_attn // heads
        self.in_proj = nn.Linear(kinds, d_attn, bias=False)
        self.qkv = nn.Linear(d_attn, 3 * d_attn, bias=False)
        self.q_norm = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm = nn.Parameter(torch.ones(self.head_dim))
        self.out = nn.Linear(d_attn, kinds, bias=False)
        nn.init.normal_(self.in_proj.weight, std=1.0 / math.sqrt(kinds))
        nn.init.normal_(self.qkv.weight, std=1.0 / math.sqrt(d_attn))
        nn.init.normal_(self.out.weight, std=0.02 / math.sqrt(2 * depth))

    @staticmethod
    def _rms(x, w):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5).to(x.dtype) * w.to(x.dtype)

    def project(self, r, cos=None, sin=None):
        """r [B, L, kinds] -> q, k, v [B, H, L, head_dim] with QK-Norm and optional RoPE."""
        b, l, _ = r.shape
        u = self.in_proj(r)
        q, k, v = self.qkv(u).view(b, l, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = self._rms(q, self.q_norm)
        k = self._rms(k, self.k_norm)
        if cos is not None:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        return q, k, v

    def forward_seq(self, r, cos=None, sin=None, attn_mask=None, is_causal=False, kv_prefix=None, return_kv=False):
        """Run FlashAttention over sequence r [B, L, kinds].
        If kv_prefix = (k_pre, v_pre) is provided, attends to cat([kv_prefix, kv_self])."""
        b, l, _ = r.shape
        q, k, v = self.project(r, cos, sin)
        k_new, v_new = k, v
        if kv_prefix is not None:
            k = torch.cat([kv_prefix[0], k], dim=2)
            v = torch.cat([kv_prefix[1], v], dim=2)
        if attn_mask is not None and attn_mask.dtype != torch.bool:
            attn_mask = attn_mask.to(q.dtype)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        out = self.out(o.transpose(1, 2).reshape(b, l, self.d_attn))
        if return_kv:
            return out, (k_new, v_new)
        return out


class HumanCorticalExpansion(nn.Module):
    """Human-proportioned regional cortical microcircuits (Nerves.cpp mass shares):
    each human brain region (Frontal 33.5%, Temporal 18.0%, Parietal 15.5%, Occipital 8.0%,
    Motor+BG 6.5%, Limbic 3.05%, etc.) expands its FlyEM cell kinds into dedicated regional
    SwiGLU cortical columns proportional to human encephalization."""

    def __init__(self, region_groups, total_kinds, depth=8):
        super().__init__()
        self.total_kinds = total_kinds
        self.region_names = []
        self.region_sizes = []
        self.gates = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        perm_parts = []
        for i, (name, idx, rk) in enumerate(region_groups):
            self.region_names.append(name)
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            self.register_buffer(f"idx_{i}", idx_t)
            perm_parts.append(idx_t)
            n_r = len(idx)
            self.region_sizes.append(n_r)
            g = nn.Linear(n_r, rk, bias=False)
            u = nn.Linear(n_r, rk, bias=False)
            d = nn.Linear(rk, n_r, bias=False)
            nn.init.normal_(g.weight, std=1.0 / math.sqrt(n_r))
            nn.init.normal_(u.weight, std=1.0 / math.sqrt(n_r))
            nn.init.normal_(d.weight, std=0.02 / math.sqrt(2 * depth))
            self.gates.append(g)
            self.ups.append(u)
            self.downs.append(d)
        perm = torch.cat(perm_parts) if perm_parts else torch.empty(0, dtype=torch.long)
        self._full_partition = (perm.numel() == total_kinds) and (torch.unique(perm).numel() == total_kinds)
        if self._full_partition:
            inv_perm = torch.empty_like(perm)
            inv_perm[perm] = torch.arange(total_kinds, dtype=torch.long)
            self.register_buffer("perm", perm, persistent=False)
            self.register_buffer("inv_perm", inv_perm, persistent=False)

    def forward(self, r):
        if self._full_partition:
            xp = r.index_select(-1, self.perm)
            parts = torch.split(xp, self.region_sizes, dim=-1)
            outs = []
            for g, u, d, x in zip(self.gates, self.ups, self.downs, parts):
                gu = F.linear(x, torch.cat([g.weight, u.weight], dim=0))
                ga, up = gu.chunk(2, dim=-1)
                outs.append(d(F.silu(ga) * up))
            return torch.cat(outs, dim=-1).index_select(-1, self.inv_perm).to(r.dtype)
        out = r.new_zeros(r.shape)
        for i in range(len(self.gates)):
            idx = getattr(self, f"idx_{i}")
            xr = r[..., idx]
            gu = F.linear(xr, torch.cat([self.gates[i].weight, self.ups[i].weight], dim=0))
            ga, up = gu.chunk(2, dim=-1)
            dr = self.downs[i](F.silu(ga) * up)
            out = out.index_copy(-1, idx, dr.to(out.dtype))
        return out


class BrainHop(nn.Module):
    """One living biophysical hop of the Human-Scaled FlyEM brain columns."""

    def __init__(self, plan, rank=384, heads=6, d_attn=384, depth=8, field=None, cells=None,
                 part=BRAIN, syn_prior=None, region_groups=None):
        super().__init__()
        n = plan.size[part]
        self.part = part
        self.within = Synapses(plan, False, part, part, syn_prior=syn_prior)
        self.tuning = Synapses(plan, True, part, part)
        # Learnable per-kind conductance gain so FlyEM synapses stay well-scaled beside cortical drive
        self.syn_gain = nn.Parameter(torch.full((n,), 2.0))
        self.attn = AxonalAttention(n, d_attn=d_attn, heads=heads, depth=depth)
        # Human-proportioned regional cortical microcircuits (block-sparse by Nerves.cpp lobes)
        self.cortical = HumanCorticalExpansion(region_groups, n, depth=depth) if region_groups else None
        # Cross-region white-matter association & dendritic SwiGLU pathway
        self.gate = nn.Linear(n, rank, bias=False)
        self.up = nn.Linear(n, rank, bias=False)
        self.down = nn.Linear(rank, n, bias=False)
        nn.init.normal_(self.gate.weight, std=1.0 / math.sqrt(n))
        nn.init.normal_(self.up.weight, std=1.0 / math.sqrt(n))
        nn.init.normal_(self.down.weight, std=0.02 / math.sqrt(2 * depth))
        self.cur_norm = nn.Parameter(torch.ones(n))
        if cells is None:
            cells = np.ones(n)
        self.membrane = Membrane(n, cells, field)

    def rates(self, v):
        return self.membrane.rates(v)

    @staticmethod
    def _centered_signal(r):
        """Zero-mean, unit-RMS firing-rate deviation around baseline so axonal attention and
        cortical SwiGLU never suffer DC-offset explosion while FlyEM synapses keep r >= 0."""
        d = r - r.mean(dim=-1, keepdim=True)
        return d * torch.rsqrt(d.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5).to(r.dtype)

    def _local_drive(self, r, h, threshold, pattern, pattern_state):
        g_excite, g_quiet = self.within.conductances(r, threshold)
        gain = F.softplus(self.syn_gain).to(r.dtype) * (1.0 + torch.tanh(self.tuning(r)))
        g_excite, g_quiet = g_excite * gain, g_quiet * gain
        ga, up = F.linear(h, torch.cat([self.gate.weight, self.up.weight], dim=0)).chunk(2, dim=-1)
        current = self.down(F.silu(ga) * up)
        if self.cortical is not None:
            current = current + self.cortical(h)
        if pattern is not None:
            current = current + pattern(r, pattern_state)
        return g_excite, g_quiet, current

    def forward_seq(self, v, cos=None, sin=None, attn_mask=None, is_causal=False, threshold=256,
                    pattern=None, pattern_state=None, kv_prefix=None, return_kv=False, extra=None):
        """Serial biophysical cortical hop:
          1. Inter-column white-matter AxonalAttention updates persistent membrane stream `v_mid`.
          2. Post-attention firing rates drive FlyEM signed conductances (`g_e`, `g_i`),
             human-proportioned regional cortical microcircuits (`HumanCorticalExpansion`),
             cross-region SwiGLU, Mushroom Body, and 3D human ephaptic membrane integration
             (linear in dendritic current `I` with Dale's-law shunting — zero tanh saturation)."""
        r1 = self.rates(v)
        h1 = self._centered_signal(r1)
        if return_kv:
            attn_drive, kv = self.attn.forward_seq(h1, cos, sin, attn_mask, is_causal, kv_prefix, return_kv=True)
        else:
            attn_drive = self.attn.forward_seq(h1, cos, sin, attn_mask, is_causal, kv_prefix, return_kv=False)
            kv = None
        v_mid = v + attn_drive

        r2 = self.rates(v_mid)
        h2 = self._centered_signal(r2)
        g_excite, g_quiet, current = self._local_drive(r2, h2, threshold, pattern, pattern_state)
        if extra is not None:
            g_excite = g_excite + extra[0]
            g_quiet = g_quiet + extra[1]
        drive = current * self.cur_norm.to(current.dtype)
        noisy = bool(pattern_state.get("noisy", False)) if pattern_state else False
        gen = pattern_state.get("generator") if pattern_state else None
        dv = self.membrane.step(torch.zeros_like(v_mid), g_excite, g_quiet, drive, noisy, gen)
        v_next = v_mid + dv
        if return_kv:
            return v_next, kv
        return v_next

    def forward(self, v, cos=None, sin=None, attn_mask=None, is_causal=False, threshold=256,
                pattern=None, pattern_state=None, kv_prefix=None, return_kv=False, extra=None):
        return self.forward_seq(
            v, cos=cos, sin=sin, attn_mask=attn_mask, is_causal=is_causal, threshold=threshold,
            pattern=pattern, pattern_state=pattern_state, kv_prefix=kv_prefix, return_kv=return_kv, extra=extra,
        )


class StaticHop(nn.Module):
    """Strictly matched ablation hop without living membrane physics (serial RMSNorm + GELU
    residual + identical white-matter AxonalAttention + FlyEM synapses + HumanCorticalExpansion)."""

    def __init__(self, plan, rank=192, heads=12, d_attn=768, depth=10, syn_prior=None, region_groups=None):
        super().__init__()
        n = plan.size[BRAIN]
        self.gain1 = nn.Parameter(torch.ones(n))
        self.bias1 = nn.Parameter(torch.zeros(n))
        self.gain2 = nn.Parameter(torch.ones(n))
        self.bias2 = nn.Parameter(torch.zeros(n))
        self.within = Synapses(plan, False, syn_prior=syn_prior)
        self.tuning = Synapses(plan, True)
        self.attn = AxonalAttention(n, d_attn=d_attn, heads=heads, depth=depth)
        self.cortical = HumanCorticalExpansion(region_groups, n, depth=depth) if region_groups else None
        self.gate = nn.Linear(n, rank, bias=False)
        self.up = nn.Linear(n, rank, bias=False)
        self.down = nn.Linear(rank, n, bias=False)
        nn.init.normal_(self.gate.weight, std=1.0 / math.sqrt(n))
        nn.init.normal_(self.up.weight, std=1.0 / math.sqrt(n))
        nn.init.normal_(self.down.weight, std=0.02 / math.sqrt(2 * depth))

    def _norm(self, x, gain, bias):
        norm = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5).to(x.dtype)
        return F.gelu(norm * gain.to(x.dtype) + bias.to(x.dtype))

    def rates(self, x):
        return self._norm(x, self.gain1, self.bias1)

    def forward_seq(self, x, cos=None, sin=None, attn_mask=None, is_causal=False, threshold=256,
                    pattern=None, pattern_state=None, kv_prefix=None, return_kv=False, extra=None):
        r1 = self._norm(x, self.gain1, self.bias1)
        if return_kv:
            attn_drive, kv = self.attn.forward_seq(r1, cos, sin, attn_mask, is_causal, kv_prefix, return_kv=True)
        else:
            attn_drive = self.attn.forward_seq(r1, cos, sin, attn_mask, is_causal, kv_prefix, return_kv=False)
            kv = None
        x_mid = x + attn_drive
        r2 = self._norm(x_mid, self.gain2, self.bias2)
        c = self.within(r2, threshold) + self.down(F.silu(self.gate(r2)) * self.up(r2))
        if self.cortical is not None:
            c = c + self.cortical(r2)
        if pattern is not None:
            c = c + pattern(r2, pattern_state)
        c = c * (1.0 + torch.tanh(self.tuning(r2)))
        x_next = x_mid + c
        if return_kv:
            return x_next, kv
        return x_next

    def forward(self, x, cos=None, sin=None, attn_mask=None, is_causal=False, threshold=256,
                pattern=None, pattern_state=None, kv_prefix=None, return_kv=False, extra=None):
        return self.forward_seq(
            x, cos=cos, sin=sin, attn_mask=attn_mask, is_causal=is_causal, threshold=threshold,
            pattern=pattern, pattern_state=pattern_state, kv_prefix=kv_prefix, return_kv=return_kv, extra=extra,
        )
