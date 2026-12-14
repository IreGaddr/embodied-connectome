"""Teaches the transformer baseline (ec/transformer.py) the same corpus: windows of 408 pieces
(the Embodied Connectome's stretch of 17 thoughts) from random places, every piece a target.
A budget of target pieces, or of hours (the pieces that fit, from the speed of its first steps).

    python -m ec.train_transformer --name tf_tokens --tokens 80000000
    python -m ec.train_transformer --name tf_hours --hours 14
"""
import argparse
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import data
from .run import RUNS, Batches, Cost, Log, PowerMeter, Schedule, fixed_windows, gpu_free, measure_flops, save
from .transformer import Transformer, TransformerConfig

SIZES = {
    # matched to the Embodied Connectome's parameters (the 16x pattern set's mind: 225 M)
    "param": dict(width=1024, layers=16, heads=16),
    # matched to its parameters outside the pattern set (56 M)
    "small": dict(width=640, layers=8, heads=10),
}


@torch.no_grad()
def validate(model, windows, micro=16):
    """Nats a piece on held-out windows of 17 thoughts, over pieces 24..407 (the thoughts the
    Embodied Connectome is scored on: every thought after the first), fill not counted."""
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(windows), micro):
        w = windows[i:i + micro].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(w[:, :-1])
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), w[:, 1:].reshape(-1), reduction="none").view(w.shape[0], -1)
        real = ~data.fill_mask(w)[:, 1:]
        ce, real = ce[:, 23:], real[:, 23:]
        total += ce[real].sum().item()
        count += int(real.sum())
    model.train()
    return total / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--size", default="param", choices=list(SIZES))
    ap.add_argument("--tokens", type=float, default=0)
    ap.add_argument("--hours", type=float, default=0)
    ap.add_argument("--snapshots", default="", help="steps at which to keep the whole state, to branch a shorter run's decay from")
    ap.add_argument("--branch-from", default="", help="a run whose snapshot this one starts from (its schedule ends at --tokens)")
    ap.add_argument("--branch-step", type=int, default=0)
    ap.add_argument("--stop-after", type=float, default=0)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--accumulate", type=int, default=2)
    ap.add_argument("--rate", type=float, default=6e-4)
    ap.add_argument("--val-every", type=int, default=250)
    a = ap.parse_args()
    free, pids = gpu_free()
    if not free:
        raise SystemExit(f"another process is computing on the GPU ({pids}): one heavy job at a time")
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "model.pt"
    state = torch.load(ck, weights_only=False) if ck.exists() else None
    if state is None and a.branch_from:
        # Warmup and the stable stretch are the other run's own (same seed, same batches); this
        # run decays at the end of its own budget: the same as having been run from the start.
        state = torch.load(RUNS / a.branch_from / f"snap_{a.branch_step}.pt", weights_only=False)
        state["settings"] = dict(state["settings"], tokens=a.tokens, total_tokens=int(a.tokens), branched_from=a.branch_from, branch_step=a.branch_step, snapshots="")
    settings = state["settings"] if state else vars(a)
    meta = data.meta()
    config = TransformerConfig(vocab=meta["vocab"], context=408, **SIZES[settings["size"]])
    torch.manual_seed(1)
    model = Transformer(config).cuda()
    counts = model.parameter_counts()
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    plain = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": plain, "weight_decay": 0.0}], lr=a.rate, betas=(0.9, 0.95), fused=True)
    batches = Batches("train", 408, seed=21)
    windows = fixed_windows("val", 408, 96)
    cost = Cost()
    if state:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        batches.restore(state["batches"])
        cost = Cost(state["cost"])
    targets_per_step = settings["micro"] * settings["accumulate"] * 407

    def micro_step(w):
        w = w.cuda(non_blocking=True)
        target = w[:, 1:].masked_fill(data.fill_mask(w)[:, 1:], -100)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(w[:, :-1])
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=-100)
        (loss / settings["accumulate"]).backward()
        return loss.detach()

    flops_per_step = state["flops_per_step"] if state else measure_flops(lambda: micro_step(batches.take(settings["micro"]))) * settings["accumulate"]
    model.zero_grad(set_to_none=True)
    model = torch.compile(model)
    total_tokens = settings.get("total_tokens") or settings["tokens"]
    if not total_tokens:
        for i in range(6):
            if i == 2:
                torch.cuda.synchronize()
                t0 = time.time()
            for _ in range(settings["accumulate"]):
                micro_step(batches.take(settings["micro"]))
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        per_step = (time.time() - t0) / 4
        total_tokens = int(settings["hours"] * 3600 / per_step * targets_per_step)
        print(f"{per_step:.3f} s a step: {total_tokens / 1e6:.0f} M pieces in {settings['hours']} h")
    settings["total_tokens"] = total_tokens
    total_steps = max(1, total_tokens // targets_per_step)
    sched = Schedule(a.rate, total_steps, warmup=150)   # (fixed: a shorter run branched from a longer one shares its warmup)
    if not state:
        (out / "config.json").write_text(json.dumps({"transformer": config.__dict__, "settings": settings, "parameters": counts,
                                                     "flops_per_step": flops_per_step, "targets_per_step": targets_per_step}, indent=2))
        print(json.dumps(counts))
    log = Log(out / "log.jsonl")
    snapshots = {int(x) for x in (settings.get("snapshots") or "").split(",") if x}
    meter = PowerMeter()
    joules0 = meter.joules
    began = last = last_save = time.time()
    bpt = meta["splits"]["train"]["tokens"] / meta["splits"]["train"]["bytes"]

    def checkpoint_now(path=None):
        save(path or ck, model=model._orig_mod.state_dict(), opt=opt.state_dict(), batches=batches.state(), cost=cost.state(),
             settings=settings, flops_per_step=flops_per_step, config=config.__dict__)

    while cost.steps < total_steps:
        if a.stop_after and time.time() - began > a.stop_after * 60:
            break
        for g in opt.param_groups:
            g["lr"] = sched(cost.steps)
        loss = 0.0
        for _ in range(settings["accumulate"]):
            loss += micro_step(batches.take(settings["micro"])).item() / settings["accumulate"]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        cost.steps += 1
        cost.tokens += targets_per_step
        cost.flops += flops_per_step
        now = time.time()
        cost.seconds += now - last
        last = now
        cost.joules += meter.joules - joules0
        joules0 = meter.joules
        if cost.steps % 20 == 0:
            log.write(step=cost.steps, nats=loss, bits_per_byte=loss / math.log(2) * bpt, lr=sched(cost.steps), **cost.summary())
        if cost.steps % settings["val_every"] == 0 or cost.steps == total_steps:
            log.write(step=cost.steps, val_nats=validate(model, windows), **cost.summary())
        if cost.steps in snapshots:
            checkpoint_now(out / f"snap_{cost.steps}.pt")
        if now - last_save > 20 * 60:
            checkpoint_now()
            last_save = now
    meter.stop()
    checkpoint_now()
    if cost.steps >= total_steps:
        torch.save({"model": model._orig_mod.state_dict(), "config": config.__dict__, "cost": cost.state(), "settings": settings,
                    "flops_per_step": flops_per_step, "parameters": counts}, out / "final.pt")
        print("done", json.dumps(cost.summary()))


if __name__ == "__main__":
    main()
