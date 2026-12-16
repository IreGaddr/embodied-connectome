"""Teaches the Embodied Connectome the corpus. A run has a budget of pieces taught (or of hours:
then the pieces it can teach in them, measured from its first steps) and picks up from its
checkpoint when stopped.

    python -m ec.train_mind --name ec16 --density 16 --hours 14
    python -m ec.train_mind --name ec0 --density 0 --tokens 20000000

Each step: stretches of 17 thoughts (408 pieces) from random places; every thought after the
first is a target, its loss the code length of its codes and its pieces given what came before
(nats a piece); near misses taught to rationale beside them. Some steps are of people of a
smaller synapse set (language share and held cells drawn along the bell curve, as the game's
Intellect draws them), so that the one set of strengths serves everyone.
"""
import argparse
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json
from pathlib import Path
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import data
from .codec import LENGTH, LEVELS, THOUGHT_LEVELS
from .mind import PIECES, ConnectomeMind, MindConfig
from .pattern import PatternSynapses
from .plan import Plan
from .run import ROOT, RUNS, Batches, Cost, Log, PowerMeter, Schedule, fixed_windows, gpu_free, measure_flops, save
from .teach import Teacher, load_codec

PLAN = ROOT / "data" / "plan" / "plan.rvmp"
LESSONS = Path.home() / "code" / "games" / "lostvale" / "external" / "mind-work"
CONNECTOME = ROOT / "data" / "plan" / "fly_connectome.rvcn"


def code_length(outs, targets, fill, first=0):
    """Nats of each target thought, [B, T]: its seven levels of codes and its 24 pieces (fill
    after a document's end is fixed by rule and not counted); `first`: the level outs[0] is."""
    total = 0.0
    for level, (out, tgt) in enumerate(zip(outs, targets), start=first):
        ce = F.cross_entropy(out.float().reshape(-1, out.shape[-1]), tgt.reshape(-1), reduction="none").view(tgt.shape)
        if level == PIECES:
            ce = ce.masked_fill(fill, 0.0)
        total = total + ce.sum(-1)
    return total


def text_nats(mind, outs, targets, fill):
    """Nats of each target thought's text [B, T]: a speaking mind's pieces alone; one that gives
    the pieces from the thought's codes pays for the codes too."""
    if mind.config.spoken:
        return code_length(outs[PIECES:], targets[PIECES:], fill, first=PIECES)
    return code_length(outs, targets, fill)


def level_nats(outs, targets):
    return [F.cross_entropy(o.float().reshape(-1, o.shape[-1]), t.reshape(-1)).item() for o, t in zip(outs, targets)]


def draw_person(rng, full):
    """(language share, held cells share) of someone drawn along the bell curve; `full` the
    whole set (the far end of the curve)."""
    if rng.random() < full:
        return 1.0, 1.0
    g = rng.normal()
    lang = 0.8 * g + math.sqrt(1 - 0.64) * rng.normal()
    learn = 0.75 * g + math.sqrt(1 - 0.5625) * rng.normal()
    return float(np.clip(0.62 + 0.11 * lang, 0.3, 1.0)), float(np.clip(0.45 + 0.16 * learn, 0.05, 1.0))


def build(config, codec, device="cuda"):
    plan = Plan(PLAN, CONNECTOME)
    return ConnectomeMind(plan, codec.vocab, codec.latent, codec.codes, config).to(device)

@torch.no_grad()
def validate(mind, teacher, windows, micro):
    """Nats a piece on held-out stretches (every target thought, true levels so far, the whole set)."""
    mind.eval()
    corrupt, neg = teacher.corrupt, teacher.negatives
    teacher.corrupt, teacher.negatives = 0.0, 0
    total, count, levels = 0.0, 0, np.zeros(len(THOUGHT_LEVELS))
    for i in range(0, len(windows), micro):
        lesson = teacher.lesson(windows[i:i + micro])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs, _ = mind(lesson["memory"], lesson["heard"], lesson["so_far"], lesson["when"], spoken=lesson["spoken"], memory_pieces=lesson["memory_pieces"])
        total += text_nats(mind, outs, lesson["targets"], lesson["fill"]).sum().item()
        count += int((~lesson["fill"]).sum())
        levels += np.array(level_nats(outs, lesson["targets"])) * windows[i:i + micro].shape[0]
    teacher.corrupt, teacher.negatives = corrupt, neg
    mind.train()
    return total / count, (levels / len(windows)).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--density", type=float, default=16.0)
    ap.add_argument("--network", default="connectome", choices=["connectome", "transformer"], help="transformer: the control, the same mind with standard blocks for the hops (ec/dense.py)")
    ap.add_argument("--width", type=int, default=1024, help="the control's column width")
    ap.add_argument("--hops", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--pattern-hops", default="2,4")
    ap.add_argument("--winners", type=float, default=0.05)
    ap.add_argument("--claws", type=int, default=6)
    ap.add_argument("--tokens", type=float, default=0, help="pieces to teach (target pieces)")
    ap.add_argument("--hours", type=float, default=0, help="or: the pieces that fit in these hours")
    ap.add_argument("--snapshots", default="", help="steps at which to keep the whole state, to branch a shorter run's decay from")
    ap.add_argument("--branch-from", default="", help="a run whose snapshot this one starts from (its schedule ends at --tokens)")
    ap.add_argument("--branch-step", type=int, default=0)
    ap.add_argument("--stop-after", type=float, default=0, help="minutes this sitting may run (0: to the end)")
    ap.add_argument("--micro", type=int, default=1, help="stretches a pass")
    ap.add_argument("--accumulate", type=int, default=16)
    ap.add_argument("--negatives", type=int, default=4, help="near misses a stretch, for rationale")
    ap.add_argument("--rationale-weight", type=float, default=0.2)
    ap.add_argument("--code-weight", type=float, default=0.1, help="the weight of the thinking's codes beside the spoken pieces")
    ap.add_argument("--full", type=float, default=0.75, help="share of steps of the whole synapse set")
    ap.add_argument("--rate", type=float, default=3e-4)
    ap.add_argument("--checkpoint", action="store_true", help="recompute each hop in the backward pass (less memory, slower)")
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--lessons", default=",".join(str(LESSONS / f"lessons_{i}.rvml") for i in range(5)),
                    help="Ragnavoxel lessons (rvmind lessons) the body is taught from, comma separated")
    ap.add_argument("--lesson-test", default=str(LESSONS / "lessons_test.rvml"))
    ap.add_argument("--lesson-share", type=float, default=0.25, help="lesson batches a step, per stretch batch")
    ap.add_argument("--lesson-batch", type=int, default=8)
    ap.add_argument("--static", action="store_true", help="the hops without the membrane (the mind before its cells lived)")
    ap.add_argument("--no-memory-pieces", action="store_true", help="the memory keeps each thought's concepts alone, not its pieces")
    ap.add_argument("--no-body", action="store_true", help="the brain alone (no eyes, body or senses)")
    ap.add_argument("--no-field", action="store_true", help="no extracellular field between kinds")
    a = ap.parse_args()

    free, pids = gpu_free()
    if not free:
        raise SystemExit(f"another process is computing on the GPU ({pids}): one heavy job at a time")
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    codec = load_codec(RUNS / "codec" / "codec.pt")
    ck = out / "mind.pt"
    state = torch.load(ck, weights_only=False) if ck.exists() else None
    if state is None and a.branch_from:
        # Warmup and the stable stretch are the other run's own (same seed, same batches); this
        # run decays at the end of its own budget: the same as having been run from the start.
        state = torch.load(RUNS / a.branch_from / f"snap_{a.branch_step}.pt", weights_only=False)
        state["settings"] = dict(state["settings"], tokens=a.tokens, total_tokens=int(a.tokens), branched_from=a.branch_from, branch_step=a.branch_step, snapshots="")
    if state:
        config = MindConfig.from_dict(state["config"])
        settings = state["settings"]
    else:
        hops = tuple(int(h) for h in a.pattern_hops.split(",")) if a.density > 0 and a.pattern_hops else ()
        if a.network == "transformer":
            hops = ()
        config = MindConfig(pattern_hops=hops, pattern=PatternSynapses(density=max(a.density, 1.0), claws=a.claws, winners=a.winners), checkpoint=a.checkpoint,
                            network=a.network, width=a.width, hops=a.hops, heads=a.heads, memory_pieces=not a.no_memory_pieces, living=not a.static, embodied=not a.no_body and not a.static, ephaptic=not a.no_field and not a.static)
        settings = vars(a)
    config.checkpoint = a.checkpoint
    torch.manual_seed(1)
    mind = build(config, codec)
    counts = mind.parameter_counts()
    teacher = Teacher(codec, config.thoughts, settings["negatives"])
    length = config.thoughts * LENGTH
    batches = Batches("train", length, seed=21)
    windows = fixed_windows("val", length, 96)
    decay, plain = [], []
    for n, p in mind.named_parameters():
        (plain if p.ndim < 2 or n.endswith("raw") else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.0}, {"params": plain, "weight_decay": 0.0}], lr=a.rate, betas=(0.9, 0.98), fused=True)
    cost = Cost()
    rng = np.random.default_rng(31)
    if state:
        mind.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        batches.restore(state["batches"])
        rng.bit_generator.state = state["rng"]
        cost = Cost(state["cost"])
    targets_per_step = settings["micro"] * settings["accumulate"] * (config.thoughts - 1) * LENGTH
    log = Log(out / "log.jsonl")
    living = mind.body is not None
    if living:
        from .bench.score import OurTokens
        from .body import LessonDraw, lesson_loss, lesson_test
        from .lessons import LessonTeacher, Lessons
        lesson_teacher = LessonTeacher(codec, OurTokens())
        draws = LessonDraw([f for f in settings.get("lessons", a.lessons).split(",") if f], np.random.default_rng(41), batch=settings.get("lesson_batch", a.lesson_batch))
        tested = Lessons(settings.get("lesson_test", a.lesson_test))
        lesson_rounds = int(round(settings.get("lesson_share", a.lesson_share) * settings["accumulate"]))
        if state and "lesson_rng" in state:
            draws.rng.bit_generator.state = state["lesson_rng"]

    def lesson_step(backward=True):
        lessons, picks, slot, thinking, share = draws.draw()
        loss, stats = lesson_loss(mind, lesson_teacher, lessons, picks, slot, thinking, share)
        if backward:
            (loss / settings["accumulate"]).backward()
        return stats

    def micro_step(tokens, lang, held, backward=True):
        lesson = teacher.lesson(tokens)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs, valence = mind(lesson["memory"], lesson["heard"], lesson["so_far"], lesson["when"], language=lang, held=held, spoken=lesson["spoken"], memory_pieces=lesson["memory_pieces"])
            t = config.thoughts - 1
            taught_outs = [o[:, :t] for o in outs]
            pieces = (~lesson["fill"]).sum()
            nats = text_nats(mind, taught_outs, lesson["targets"], lesson["fill"]).sum() / pieces
            thinking = code_length(taught_outs[:PIECES], lesson["targets"][:PIECES], lesson["fill"]).sum() / pieces if config.spoken else 0.0
            label = lesson["valence"]
            taught = label >= 0
            bce = F.binary_cross_entropy_with_logits(valence.float(), label.clamp_min(0), reduction="none")
            pos, neg = taught & (label > 0.5), taught & (label < 0.5)
            rationale = 0.5 * (bce[pos].mean() + (bce[neg].mean() if neg.any() else 0.0))
            loss = nats + settings.get("code_weight", 0.1) * thinking + settings["rationale_weight"] * rationale
        if backward:
            (loss / settings["accumulate"]).backward()
        right = ((valence.float() > 0) == (label > 0.5))[taught].float().mean()
        return nats.detach(), rationale.detach(), right.detach(), [o[:, :t] for o in outs], lesson["targets"]

    if not state or "flops_per_step" not in state:
        # (counted on one stretch, uncompiled: the operations a step executes are that many times it)
        flops_one = measure_flops(lambda: micro_step(batches.take(1), 1.0, 1.0))
        mind.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        flops_per_step = flops_one * settings["micro"] * settings["accumulate"]
        if living:
            draws.thinking, keep = 0.5, draws.thinking
            flops_lesson = measure_flops(lambda: lesson_step())
            draws.thinking = keep
            mind.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            flops_per_step += flops_lesson * lesson_rounds
    else:
        flops_per_step = state["flops_per_step"]
    for h in mind.hops:
        h.compile()
    if living:
        for h in mind.body.hops:
            h.eye.compile()
            h.body.compile()

    total_tokens = settings.get("total_tokens") or settings["tokens"]
    if not total_tokens:
        # The pieces that fit in the hours, from the speed of a few steps.
        t0 = time.time()
        for i in range(4):
            for _ in range(settings["accumulate"]):
                micro_step(batches.take(settings["micro"]), 1.0, 1.0)
            for _ in range(lesson_rounds if living else 0):
                lesson_step()
            mind.zero_grad(set_to_none=True)
            if i == 0:
                torch.cuda.synchronize()
                t0 = time.time()
        torch.cuda.synchronize()
        per_step = (time.time() - t0) / 3
        total_tokens = int(settings["hours"] * 3600 / per_step * targets_per_step)
        print(f"{per_step:.2f} s a step: {total_tokens / 1e6:.1f} M pieces in {settings['hours']} h")
    settings["total_tokens"] = total_tokens
    total_steps = max(1, total_tokens // targets_per_step)
    sched = Schedule(a.rate, total_steps, warmup=min(300, total_steps // 10))
    if not state:
        (out / "config.json").write_text(json.dumps({"mind": config.to_dict(), "settings": settings, "parameters": counts,
                                                     "flops_per_step": flops_per_step, "targets_per_step": targets_per_step}, indent=2))
        print(json.dumps(counts))

    snapshots = {int(x) for x in (settings.get("snapshots") or "").split(",") if x}
    meter = PowerMeter()
    joules0 = meter.joules
    began = time.time()
    last = began
    last_save = began

    def checkpoint_now(path=None):
        save(path or ck, model=mind.state_dict(), opt=opt.state_dict(), batches=batches.state(), rng=rng.bit_generator.state, cost=cost.state(),
             config=config.to_dict(), settings=settings, flops_per_step=flops_per_step, **({"lesson_rng": draws.rng.bit_generator.state} if living else {}))

    while cost.steps < total_steps:
        if a.stop_after and time.time() - began > a.stop_after * 60:
            break
        for g in opt.param_groups:
            g["lr"] = sched(cost.steps)
        lang, held = draw_person(rng, settings["full"])
        sums = np.zeros(3)
        for _ in range(settings["accumulate"]):
            nats, rat, right, _, _ = micro_step(batches.take(settings["micro"]), lang, held)
            sums += np.array([nats.item(), rat.item(), right.item()])
        lessons_now = {}
        for _ in range(lesson_rounds if living else 0):
            for k, v in lesson_step().items():
                lessons_now.setdefault(k, []).append(v)
        torch.nn.utils.clip_grad_norm_(mind.parameters(), 1.0)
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
        sums /= settings["accumulate"]
        if cost.steps % 10 == 0:
            log.write(step=cost.steps, nats=sums[0], bits_per_byte=sums[0] / math.log(2) * data.meta()["splits"]["train"]["tokens"] / data.meta()["splits"]["train"]["bytes"],
                      rationale=sums[1], rationale_right=sums[2], language=lang, held=held, lr=sched(cost.steps),
                      **{k: (np.mean(v, 0).tolist() if isinstance(v[0], list) else float(np.mean(v))) for k, v in lessons_now.items()},
                      gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), gpu_reserved_gb=round(torch.cuda.memory_reserved() / 2**30, 2), **cost.summary())
            torch.cuda.reset_peak_memory_stats()
        if cost.steps % settings["val_every"] == 0 or cost.steps == total_steps:
            v, lv = validate(mind, teacher, windows, settings["micro"])
            log.write(step=cost.steps, val_nats=v, val_levels=lv, **(lesson_test(mind, lesson_teacher, tested) if living else {}), **cost.summary())
        if cost.steps in snapshots:
            checkpoint_now(out / f"snap_{cost.steps}.pt")
        if now - last_save > 20 * 60:
            checkpoint_now()
            last_save = now
    meter.stop()
    checkpoint_now()
    if cost.steps >= total_steps:
        torch.save({"model": mind.state_dict(), "config": config.to_dict(), "cost": cost.state(), "settings": settings,
                    "flops_per_step": flops_per_step, "parameters": counts}, out / "final.pt")
        print("done", json.dumps(cost.summary()))


if __name__ == "__main__":
    main()
