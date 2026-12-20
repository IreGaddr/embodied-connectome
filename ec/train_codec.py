"""Trains the NCM multiscale residual VQ-VAE tokenizer (ec/codec.py) on the corpus with
nested dropout (arXiv:2610.14162) so every coarse level carries decodable semantic structure
and full depth achieves ~98-99%+ token recovery.

    python -m ec.train_codec --minutes 15
"""
import argparse
import random
import time

import torch
import torch.nn.functional as F

from . import data
from .codec import LENGTH, LEVELS, Codec
from .run import RUNS, Batches, Cost, Log, PowerMeter, Schedule, measure_flops, save


@torch.no_grad()
def evaluate(codec, tokens, chunk=256):
    """Token accuracy and cross-entropy at every scale level, plus codebook usage."""
    codec.eval()
    n_lv = len(codec.levels)
    accs = [0.0] * n_lv
    exacts = [0.0] * n_lv
    ces = [0.0] * n_lv
    used_sets = [set() for _ in range(n_lv)]
    total = 0
    for i in range(0, len(tokens), chunk):
        tok = tokens[i:i + chunk]
        bs = tok.shape[0]
        total += bs
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = codec.encode(tok)
            ids, _, _, partials = codec.quantize(z, learn=False, return_partials=True)
        for lv, p in enumerate(partials):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = codec.decode(p)
            pred = logits.argmax(-1)
            accs[lv] += float((pred == tok).float().mean()) * bs
            exacts[lv] += float((pred == tok).all(-1).float().mean()) * bs
            ces[lv] += float(F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tok.reshape(-1))) * bs
            used_sets[lv].update(torch.unique(ids[lv]).tolist())
    codec.train()
    accs = [x / total for x in accs]
    exacts = [x / total for x in exacts]
    ces = [x / total for x in ces]
    return {"val_accuracy": accs[-1], "val_exact": exacts[-1], "level_acc": [round(x, 4) for x in accs],
            "level_ce": [round(x, 3) for x in ces], "codebook_used": [len(s) for s in used_sets]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="codec")
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--rate", type=float, default=8e-4)
    ap.add_argument("--steps", type=int, default=16000, help="schedule length")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--latent", type=int, default=64)
    ap.add_argument("--codes", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--nested-weight", type=float, default=0.35, help="weight of nested-dropout coarse reconstruction loss")
    a = ap.parse_args()
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    m = data.meta()
    codec = Codec(m["vocab"], width=a.width, latent=a.latent, codes=a.codes, layers=a.layers, heads=a.heads).cuda()
    decay = [p for n, p in codec.named_parameters() if p.ndim >= 2]
    plain = [p for n, p in codec.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": plain, "weight_decay": 0.0}],
                            lr=a.rate, betas=(0.9, 0.95), fused=True)
    batches = Batches("train", LENGTH, seed=11)
    val = Batches("val", LENGTH, seed=12).take(2048).cuda()
    cost = Cost()
    ck = out / "codec.pt"
    if ck.exists():
        s = torch.load(ck, weights_only=False)
        codec.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        batches.restore(s["batches"])
        cost = Cost(s["cost"])
    sched = Schedule(a.rate, a.steps, min(400, a.steps // 10))
    log = Log(out / "log.jsonl")
    meter = PowerMeter()
    joules0 = 0.0
    rng = random.Random(17 + cost.steps)

    def step(tokens, learn=True, nested_lv=0):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            full_logits, coarse_logits, ids, commit = codec(tokens, learn=learn, nested_level=nested_lv)
            full_ce = F.cross_entropy(full_logits.float().reshape(-1, full_logits.shape[-1]), tokens.reshape(-1))
            coarse_ce = F.cross_entropy(coarse_logits.float().reshape(-1, coarse_logits.shape[-1]), tokens.reshape(-1))
            loss = full_ce + a.nested_weight * coarse_ce + 0.25 * commit
        loss.backward()
        return loss, full_ce.detach(), coarse_ce.detach(), commit.detach()

    flops_per_step = measure_flops(lambda: step(batches.take(a.batch).cuda(), learn=False, nested_lv=0))
    opt.zero_grad(set_to_none=True)
    start = time.time()
    last = start
    while time.time() - start < a.minutes * 60 and cost.steps < a.steps:
        for g in opt.param_groups:
            g["lr"] = sched(cost.steps)
        tokens = batches.take(a.batch).cuda(non_blocking=True)
        nested_lv = rng.randrange(0, len(LEVELS) - 1)
        loss, full_ce, coarse_ce, commit = step(tokens, learn=True, nested_lv=nested_lv)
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
            ev = evaluate(codec, val)
            log.write(step=cost.steps, loss=loss.item(), full_ce=full_ce.item(), coarse_ce=coarse_ce.item(),
                      commit=commit.item(), lr=sched(cost.steps), **ev, **cost.summary())
        if cost.steps % 2000 == 0:
            save(ck, model=codec.state_dict(), opt=opt.state_dict(), batches=batches.state(), cost=cost.state(), config=codec.config)
    meter.stop()
    ev = evaluate(codec, val)
    log.write(step=cost.steps, final=True, **ev, **cost.summary())
    save(ck, model=codec.state_dict(), opt=opt.state_dict(), batches=batches.state(), cost=cost.state(), config=codec.config)


if __name__ == "__main__":
    main()
