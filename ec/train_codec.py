"""Teaches the tokenizer of thoughts (ec/codec.py) on the corpus: 24-piece thoughts from random
places, reconstructed from their seven levels of codes. Picks up where the last run left off.

    python -m ec.train_codec --minutes 50
"""
import argparse
import time

import torch
import torch.nn.functional as F

from . import data
from .codec import LENGTH, Codec
from .run import RUNS, Batches, Cost, Log, PowerMeter, Schedule, measure_flops, save


def accuracy(codec, tokens):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits, _, _ = codec(tokens)
    return (logits.argmax(-1) == tokens).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=50)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--rate", type=float, default=6e-4)
    ap.add_argument("--steps", type=int, default=24000, help="the schedule's length")
    a = ap.parse_args()
    out = RUNS / "codec"
    out.mkdir(parents=True, exist_ok=True)
    m = data.meta()
    codec = Codec(m["vocab"]).cuda()
    opt = torch.optim.AdamW(codec.parameters(), lr=a.rate, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    batches = Batches("train", LENGTH, seed=11)
    val = Batches("val", LENGTH, seed=12).take(4096).cuda()
    cost = Cost()
    ck = out / "codec.pt"
    if ck.exists():
        s = torch.load(ck, weights_only=False)
        codec.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        batches.restore(s["batches"])
        cost = Cost(s["cost"])
    sched = Schedule(a.rate, a.steps, 500)
    log = Log(out / "log.jsonl")
    meter = PowerMeter()
    joules0 = 0.0

    def step(tokens, learn=True):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, ids, commit = codec(tokens, learn=learn)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tokens.reshape(-1)) + 0.25 * commit
        loss.backward()
        return loss

    flops_per_step = measure_flops(lambda: step(batches.take(a.batch).cuda(), learn=False))
    opt.zero_grad(set_to_none=True)
    start = time.time()
    last = start
    while time.time() - start < a.minutes * 60 and cost.steps < a.steps:
        for g in opt.param_groups:
            g["lr"] = sched(cost.steps)
        tokens = batches.take(a.batch).cuda(non_blocking=True)
        loss = step(tokens)
        torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        cost.steps += 1
        cost.tokens += tokens.numel()
        cost.flops += flops_per_step
        now = time.time()
        cost.seconds += now - last
        last = now
        cost.joules += meter.joules - joules0
        joules0 = meter.joules
        if cost.steps % 200 == 0:
            codec.eval()
            log.write(step=cost.steps, loss=loss.item(), val_accuracy=accuracy(codec, val), lr=sched(cost.steps), **cost.summary())
            codec.train()
        if cost.steps % 2000 == 0:
            save(ck, model=codec.state_dict(), opt=opt.state_dict(), batches=batches.state(), cost=cost.state(), config=codec.config)
    meter.stop()
    codec.eval()
    log.write(step=cost.steps, val_accuracy=accuracy(codec, val), final=True, **cost.summary())
    save(ck, model=codec.state_dict(), opt=opt.state_dict(), batches=batches.state(), cost=cost.state(), config=codec.config)


if __name__ == "__main__":
    main()
