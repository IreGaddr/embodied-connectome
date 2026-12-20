"""The living cell: conductance-based membrane physics driving the FlyEM connectome.

Each kind of nerve cell in a column is a population whose state is its membrane potential V
(measured from rest, in units of 65 mV: rest 0, excitatory reversal potential E_e = +1,
inhibitory reversal potential E_i = -10/65). A hop integrates the membrane ODE exactly over
one step (exponential Euler) with conductances held across the step:

    C dV/dt = g_L (E_L - V) + g_e (E_e - V) + g_i (E_i - V) + I

  g_L       the resting leak conductance of each cell kind (learnt, positive).
  g_e, g_i  synaptic conductances opened by presynaptic firing through the FlyEM wiring plan
            (excitatory acetylcholine channels reversing at E_e = 0 mV; inhibitory GABA,
            glutamate-Cl, histamine channels at E_i = -75 mV), modulated by aminergic gain.
  I         dendritic/axonal currents (long-range axonal projections, weak connections,
            mushroom body output, and ephaptic extracellular field).

Divisive homeostasis (shunting normalization across each column's population) keeps membrane
potentials within the active dynamic range of the population F-I curve, preventing neuronal
saturation while preserving relative membrane dynamics across cell kinds.

Channel noise scales as sigma / sqrt(N) * sqrt(dt/C) where N is each kind's cell count in
the FlyEM male CNS. Ephaptic coupling uses the leading eigenmodes of the 3D volume-conductor
kernel built from FlyEM synapse coordinates (ec/geometry.py).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

E_EXCITE = 1.0                 # 0 mV, from a rest of -65 mV, in units of 65 mV
E_QUIET = -10.0 / 65.0         # -75 mV
SINGLE_CELL_NOISE = 1.0 / 65.0  # 1 mV


class _Step(torch.autograd.Function):
    """Exact exponential Euler membrane step, keeping only its inputs for backward:

        g_e, g_i = relu(g_excite), relu(g_quiet);  total = leak + g_e + g_i
        settle = (g_e E_e + g_i E_i + current) / total;  d = exp(-k total)
        v' = settle + (v - settle) d"""

    @staticmethod
    def forward(ctx, v, g_excite, g_quiet, current, leak, k):
        g_e, g_i = F.relu(g_excite), F.relu(g_quiet)
        total = leak + g_e + g_i
        settle = (g_e * E_EXCITE + g_i * E_QUIET + current) / total
        d = torch.exp(-k * total)
        ctx.save_for_backward(v, g_excite, g_quiet, current, leak, k)
        return settle + (v - settle) * d

    @staticmethod
    def backward(ctx, grad):
        v, g_excite, g_quiet, current, leak, k = ctx.saved_tensors
        g_e, g_i = F.relu(g_excite), F.relu(g_quiet)
        total = leak + g_e + g_i
        settle = (g_e * E_EXCITE + g_i * E_QUIET + current) / total
        d = torch.exp(-k * total)
        through_settle = grad * (1.0 - d) / total
        gap = grad * (v - settle) * d
        through_total = -gap * k
        grad_v = grad * d
        grad_current = through_settle
        grad_e = (through_settle * (E_EXCITE - settle) + through_total) * (g_excite > 0)
        grad_i = (through_settle * (E_QUIET - settle) + through_total) * (g_quiet > 0)
        lead = tuple(range(grad.dim() - 1))
        grad_leak = (through_total - through_settle * settle).sum(lead) if ctx.needs_input_grad[4] else None
        grad_k = (-gap * total).sum(lead) if ctx.needs_input_grad[5] else None
        return grad_v, grad_e, grad_i, grad_current, grad_leak, grad_k


class _Current(torch.autograd.Function):
    """Membrane current at potential v: -leak v + g_e (E_e - v) + g_i (E_i - v) + current."""

    @staticmethod
    def forward(ctx, v, g_excite, g_quiet, current, leak):
        ctx.save_for_backward(v, g_excite, g_quiet, leak)
        return -leak * v + F.relu(g_excite) * (E_EXCITE - v) + F.relu(g_quiet) * (E_QUIET - v) + current

    @staticmethod
    def backward(ctx, grad):
        v, g_excite, g_quiet, leak = ctx.saved_tensors
        g_e, g_i = F.relu(g_excite), F.relu(g_quiet)
        grad_v = -grad * (leak + g_e + g_i)
        grad_e = grad * (E_EXCITE - v) * (g_excite > 0)
        grad_i = grad * (E_QUIET - v) * (g_quiet > 0)
        grad_leak = (-grad * v).sum(tuple(range(grad.dim() - 1))) if ctx.needs_input_grad[4] else None
        return grad_v, grad_e, grad_i, grad, grad_leak


def _inverse_softplus(y):
    return math.log(math.expm1(y))


class Membrane(nn.Module):
    """Conductance-based membrane physics with divisive homeostatic firing rates."""

    def __init__(self, n, cells, field=None, divisive_homeostasis=True):
        """cells [n]: each kind's cell count in the fly (for population channel noise);
        field: (U [n, r], lam [r]) leading eigenmodes of the FlyEM ephaptic kernel, or None."""
        super().__init__()
        self.n = n
        self.divisive_homeostasis = divisive_homeostasis
        # Biophysical time constant ratio dt/C ~ 0.5 with leak ~ 0.4 keeps membrane potentials
        # cleanly near O(1) inside [E_i, E_e] with strong gradient flow across all 8 hops.
        self.leak_raw = nn.Parameter(torch.full((n,), _inverse_softplus(0.40)))
        self.step_raw = nn.Parameter(torch.full((n,), _inverse_softplus(0.50)))       # dt / C
        self.theta = nn.Parameter(torch.zeros(n))
        self.spread_raw = nn.Parameter(torch.full((n,), _inverse_softplus(0.65)))
        self.noise_raw = nn.Parameter(torch.full((n,), _inverse_softplus(SINGLE_CELL_NOISE)))
        cells = np.maximum(np.asarray(cells, dtype=np.float64), 1.0)
        self.register_buffer("cells_root", torch.tensor(np.sqrt(cells), dtype=torch.float32))
        if field is not None:
            u, lam = field
            self.register_buffer("field_u", torch.as_tensor(u, dtype=torch.float32))
            self.register_buffer("field_lam", torch.as_tensor(lam, dtype=torch.float32))
            self.coupling_raw = nn.Parameter(torch.full((n,), _inverse_softplus(0.02)))
        else:
            self.field_u = None

    def normalized(self, v):
        """Divisive homeostatic normalization of column membrane potential."""
        return v * torch.rsqrt(v.float().pow(2).mean(-1, keepdim=True) + 1e-5).to(v.dtype)

    def rates(self, v):
        """Population firing rate in (0, 1) from homeostatically normalized membrane potential."""
        u = self.normalized(v) if self.divisive_homeostasis else v
        spread = F.softplus(self.spread_raw).to(v.dtype) + 0.05
        return torch.sigmoid((u - self.theta.to(v.dtype)) / spread)

    def field(self, current):
        """Extracellular ephaptic field current on each kind from all kinds' membrane currents."""
        if self.field_u is None:
            return None
        u = self.field_u.to(current.dtype)
        modes = (current @ u) * self.field_lam.to(current.dtype)
        return F.softplus(self.coupling_raw).to(current.dtype) * (modes @ u.t())

    def step(self, v, g_excite, g_quiet, current, noisy=False, generator=None):
        """Exact exponential Euler membrane step with optional ephaptic field and channel noise."""
        dt = v.dtype
        leak = F.softplus(self.leak_raw).to(dt) + 1e-3
        k = F.softplus(self.step_raw).to(dt)
        compiling = torch.compiler.is_compiling()
        if self.field_u is not None:
            if compiling:
                membrane_current = (
                    -leak * v
                    + F.relu(g_excite) * (E_EXCITE - v)
                    + F.relu(g_quiet) * (E_QUIET - v)
                    + current
                )
            else:
                membrane_current = _Current.apply(v, g_excite, g_quiet, current, leak)
            current = current + self.field(membrane_current)
        if compiling:
            g_e, g_i = F.relu(g_excite), F.relu(g_quiet)
            total = leak + g_e + g_i
            settle = (g_e * E_EXCITE + g_i * E_QUIET + current) / total
            d = torch.exp(-k * total)
            v = settle + (v - settle) * d
        else:
            v = _Step.apply(v, g_excite, g_quiet, current, leak, k)
        if noisy:
            sigma = F.softplus(self.noise_raw).to(dt) / self.cells_root.to(dt) * torch.sqrt(k)
            if generator is None:
                v = v + sigma * torch.randn_like(v)
            else:
                v = v + sigma * torch.randn(v.shape, device=v.device, generator=generator).to(dt)
        return v
