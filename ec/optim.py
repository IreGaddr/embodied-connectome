"""Blackwell (RTX 5070 / sm_120) optimizer, FP8, and WDDM VRAM helpers for Embodied Connectome.

Supports:
  - adamw:     standard PyTorch fused AdamW (16 B/param total)
  - adamw8bit: torchao 8-bit AdamW (drops optimizer states 4x: 8 B -> 2 B/param)
  - adamw4bit: torchao 4-bit AdamW (drops optimizer states 8x: 8 B -> 1 B/param)
  - muon:      Newton-Schulz orthogonalized momentum on 2D cortical/attention matrices (1 buffer = 50%
               optimizer VRAM + faster convergence) paired with AdamW8bit/AdamW on 1D/embedding/synapse params
  - FP8:       torchao native Blackwell sm_120 FP8 Tensor Core training on eligible large nn.Linear layers
"""
import os
import sys
import torch
import torch.nn as nn


def configure_rtx5070(vram_cap: float = 0.0):
    """Enable fast Tensor Core matmul paths and optional WDDM VRAM safety ceiling on Windows."""
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available() and vram_cap > 0.0 and vram_cap < 1.0:
        try:
            torch.cuda.set_per_process_memory_fraction(float(vram_cap), 0)
        except Exception:
            pass


def _zeropower_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz iteration (Keller Jordan / Muon) in BF16 on Tensor Cores."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.bfloat16()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.mT
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.mT
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.mT
    return x


class MuonWithAuxAdam(torch.optim.Optimizer):
    """Hybrid Muon (for 2D dense hidden matrices) + AdamW (for embeddings, synapses, 1D params).

    Uses a single BF16 momentum buffer per Muon matrix (2 B/param vs 8 B/param for FP32 AdamW),
    freeing gigabytes of VRAM on 12 GB GPUs while accelerating convergence.
    """

    def __init__(self, muon_params, aux_groups, lr=1e-2, momentum=0.95, weight_decay=0.05,
                 ns_steps=5, aux_lr=5e-4, aux_8bit=False):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(muon_params, defaults)
        self._aux_lr_ratio = aux_lr / max(lr, 1e-12)
        aux_cls = torch.optim.AdamW
        if aux_8bit:
            try:
                from torchao.optim import AdamW8bit
                aux_cls = AdamW8bit
            except Exception:
                pass
        kwargs = dict(lr=aux_lr, betas=(0.9, 0.95))
        if aux_cls is torch.optim.AdamW:
            kwargs["fused"] = torch.cuda.is_available()
        self.aux = aux_cls(aux_groups, **kwargs)

    @property
    def all_param_groups(self):
        return self.param_groups + self.aux.param_groups

    def set_lr(self, lr: float):
        for g in self.param_groups:
            if isinstance(g["lr"], torch.Tensor):
                g["lr"].fill_(lr)
            else:
                g["lr"] = lr
        aux_lr = lr * self._aux_lr_ratio
        for g in self.aux.param_groups:
            if isinstance(g["lr"], torch.Tensor):
                g["lr"].fill_(aux_lr)
            else:
                g["lr"] = aux_lr

    def zero_grad(self, set_to_none: bool = True):
        super().zero_grad(set_to_none=set_to_none)
        self.aux.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p, dtype=torch.bfloat16)
                buf = st["buf"]
                buf.mul_(beta).add_(g.bfloat16(), alpha=1.0 - beta)
                upd = g.bfloat16().lerp(buf, beta)  # Nesterov lookahead
                orth = _zeropower_newtonschulz5(upd, steps=steps)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth.to(p.dtype), alpha=-lr * scale)
        self.aux.step()
        return loss

    def state_dict(self):
        return {"muon": super().state_dict(), "aux": self.aux.state_dict()}

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict["muon"])
        self.aux.load_state_dict(state_dict["aux"])


def set_optimizer_lr(opt: torch.optim.Optimizer, lr: float):
    """Safely update learning rate for PyTorch AdamW, torchao 8-bit/4-bit AdamW (Tensor LR), and Muon."""
    if isinstance(opt, MuonWithAuxAdam):
        opt.set_lr(lr)
    else:
        for g in opt.param_groups:
            if isinstance(g["lr"], torch.Tensor):
                g["lr"].fill_(lr)
            else:
                g["lr"] = lr


def make_optimizer(model: nn.Module, kind: str = "adamw", lr: float = 5e-4, weight_decay: float = 0.1):
    """Build optimizer with proper parameter grouping for ConnectomeMind / ChessConnectome."""
    decay, plain, muon_2d = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_plain = (
            p.ndim < 2 or n.endswith("raw") or "embed" in n or n.startswith("word.")
            or "to_pieces" in n or "to_codes" in n or "which" in n or "place" in n or "pos" in n
        )
        if is_plain:
            plain.append(p)
        else:
            decay.append(p)
            if p.ndim == 2 and min(p.shape) >= 16:
                muon_2d.append(p)

    kind = (kind or "adamw").lower()
    if kind == "muon" and muon_2d:
        muon_ids = {id(p) for p in muon_2d}
        aux_decay = [p for p in decay if id(p) not in muon_ids]
        aux_groups = [{"params": aux_decay, "weight_decay": weight_decay}, {"params": plain, "weight_decay": 0.0}]
        return MuonWithAuxAdam(muon_2d, aux_groups, lr=lr * 8.0, weight_decay=weight_decay * 0.5, aux_lr=lr)

    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": plain, "weight_decay": 0.0}]
    if kind == "adamw8bit":
        from torchao.optim import AdamW8bit
        return AdamW8bit(groups, lr=lr, betas=(0.9, 0.95))
    if kind == "adamw4bit":
        from torchao.optim import AdamW4bit
        return AdamW4bit(groups, lr=lr, betas=(0.9, 0.95))
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=torch.cuda.is_available())


def enable_blackwell_fp8(model: nn.Module) -> int:
    """Convert eligible large 2D nn.Linear layers to native Blackwell sm_120 FP8 Tensor Core training."""
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    converted = [0]

    def _filter(mod: nn.Module, fqn: str) -> bool:
        if not isinstance(mod, nn.Linear):
            return False
        if any(skip in fqn for skip in ("to_pieces", "to_codes", "valence", "geo_proj", "dan_gate")):
            return False
        in_f, out_f = mod.in_features, mod.out_features
        ok = (in_f % 16 == 0) and (out_f % 16 == 0) and (in_f * out_f >= 65536)
        if ok:
            converted[0] += 1
        return ok

    convert_to_float8_training(model, config=Float8LinearConfig(), module_filter_fn=_filter)
    return converted[0]
