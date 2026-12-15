"""The living cell: what makes the plan's wiring fire.

Each kind of nerve cell in a column is a population whose state is its membrane potential V
(measured from rest, in units of 65 mV: rest 0, the excitatory reversal potential +1, i.e. 0 mV).
A hop is one step of the membrane's own physics, integrated exactly over the step
(exponential Euler) with every conductance held through it:

    C dV/dt = g_L (E_L - V) + g_e (E_e - V) + g_i (E_i - V) + I

  g_L       the leak: each kind's resting conductance (learnt, kept positive).
  g_e, g_i  synaptic conductances: the plan's connections, each with its learnt strength, opened
            by the sending kinds' firing (ec/connectome.py: excitatory connections, those whose
            sending kind releases acetylcholine, open channels reversing at E_e = 0 mV; quieting
            ones, GABA, glutamate on its chloride channel and histamine, at E_i = -75 mV; a kind
            of unknown transmitter does whichever its learnt sign says). The amines turn the gain
            of a cell's synaptic conductances up or down.
  I         currents that are not a synapse's conductance: the drive the senses and words put in
            (the input current of the column), the weak connections' path and the mushroom body
            (ec/pattern.py), and the field of the neighbouring cells (below).

A kind's firing is the share of its cells above threshold: rate = sigmoid((V - theta) / s), the
threshold and spread its own (learnt). What the cells pass to one another is that rate.

Channel noise. A cell's ion channels open and close at random; over a population of N cells
the membrane's fluctuation shrinks as 1/sqrt(N). Each step adds sigma / sqrt(N) sqrt(dt/C)
Gaussian noise, sigma the single cell's (1 mV, learnt from there), N the kind's cells in the fly
(ec/plan.py), while learning and when imagining; scoring uses the expected path.

The field (ephaptic coupling). Every kind's membrane current flows out through the tissue and
raises an extracellular potential around its synapses; cells sitting in that field are pushed
by it. In a volume conductor of conductivity sigma_tissue the potential of a current source I at
distance r is I / (4 pi sigma_tissue r). ec/geometry.py builds, from the FlyEM synapse
positions, the mean of that kernel between the synapse sites of every pair of kinds: K. The
field current on kind i is kappa_i (K I_m)_i, with I_m the kinds' membrane currents at the
step's start and kappa_i each kind's coupling to the field (learnt, kept positive, starting
small: ephaptic effects are a few percent of synaptic drive). K is kept as its leading
eigenmodes (K = U diag(lambda) U^T), which hold nearly all of it.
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
    """The exact step of the membrane, its four inputs the only tensors kept for the backward
    pass (the rest, cheap, is worked again there):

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
    """The membrane's current at a potential: -leak v + g_e (E_e - v) + g_i (E_i - v) + current
    (g_e, g_i the conductances made non-negative), keeping only its inputs."""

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
    """The membrane physics of one part's kinds (n of them)."""

    def __init__(self, n, cells, field=None):
        """cells [n]: each kind's cells in the fly (its population, for the channel noise);
        field: (U [n, r], lam [r]) the leading eigenmodes of the field kernel, or None."""
        super().__init__()
        self.n = n
        self.leak_raw = nn.Parameter(torch.full((n,), _inverse_softplus(1.0)))
        self.step_raw = nn.Parameter(torch.full((n,), _inverse_softplus(0.7)))       # dt / C
        self.theta = nn.Parameter(torch.full((n,), 0.25))                             # about -49 mV
        self.spread_raw = nn.Parameter(torch.full((n,), _inverse_softplus(0.08)))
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

    def rates(self, v):
        spread = F.softplus(self.spread_raw).to(v.dtype) + 1e-3
        return torch.sigmoid((v - self.theta.to(v.dtype)) / spread)

    def field(self, current):
        """The field current on every kind from all the kinds' membrane currents [..., n]."""
        if self.field_u is None:
            return None
        u = self.field_u.to(current.dtype)
        modes = (current @ u) * self.field_lam.to(current.dtype)
        return F.softplus(self.coupling_raw).to(current.dtype) * (modes @ u.t())

    def step(self, v, g_excite, g_quiet, current, noisy=False, generator=None):
        """One step of the membrane: v, the conductances and the other currents [..., n] -> the
        next v. The field of the kinds' membrane currents at the step's start is added."""
        dt = v.dtype
        leak = F.softplus(self.leak_raw).to(dt)
        if self.field_u is not None:
            membrane_current = _Current.apply(v, g_excite, g_quiet, current, leak)
            current = current + self.field(membrane_current)
        v = _Step.apply(v, g_excite, g_quiet, current, leak, F.softplus(self.step_raw).to(dt))
        if noisy:
            sigma = F.softplus(self.noise_raw).to(dt) / self.cells_root.to(dt) * torch.sqrt(F.softplus(self.step_raw).to(dt))
            if generator is None:
                v = v + sigma * torch.randn_like(v)
            else:
                v = v + sigma * torch.randn(v.shape, device=v.device, generator=generator).to(dt)
        return v
