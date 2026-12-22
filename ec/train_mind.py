"""Trains the Embodied Connectome on FineWeb-Edu text + Next-Concept Modeling (arXiv:2610.14162)
+ Mushroom Body rationale + headless Ragnavoxel embodied sensory-motor lives.

    python -m ec.train_mind --name ec_v2 --tokens 20000000
    python -m ec.train_mind --name ec_v2_full --hours 14
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F

from . import data
from .codec import LENGTH, LEVELS
from .mind import ConnectomeMind, MindConfig
from .optim import MuonWithAuxAdam, configure_rtx5070, enable_blackwell_fp8, make_optimizer, set_optimizer_lr
from .pattern import PatternSynapses
from .plan import Plan
from .run import ROOT, RUNS, Batches, Cost, Log, PowerMeter, Schedule, TargetSchedule, fixed_windows, gpu_free, measure_flops, save
from .teach import Teacher, load_codec

PLAN = ROOT / "data" / "plan" / "plan.rvmp"
LESSONS = Path.home() / "code" / "games" / "lostvale" / "external" / "mind-work"
CONNECTOME = ROOT / "data" / "plan" / "fly_connectome.rvcn"


def draw_person(rng, full):
    """Draw (language share, held KC share) along the bell curve; `full` uses the complete set."""
    if rng.random() < full:
        return 1.0, 1.0
    g = rng.normal()
    lang = 0.8 * g + math.sqrt(1 - 0.64) * rng.normal()
    learn = 0.75 * g + math.sqrt(1 - 0.5625) * rng.normal()
    return float(np.clip(0.62 + 0.11 * lang, 0.3, 1.0)), float(np.clip(0.45 + 0.16 * learn, 0.05, 1.0))


def build(config, codec, device="cuda"):
    plan = Plan(PLAN, CONNECTOME)
    return ConnectomeMind(plan, codec.vocab, codec.latent, codec.codes, config, levels=codec.levels).to(device)


@torch.no_grad()
def validate(mind, teacher, windows, micro=4):
    """Exact apples-to-apples validation against `train_transformer.py`:
    - val_nats: next-token CE over pieces 24..407 (thoughts 1..16, excluding fill).
    - val_levels: per-level NCM block-causal cross-entropy across all 8 scales."""
    mind.eval()
    corrupt, neg, ncm_t = teacher.corrupt, teacher.negatives, teacher.ncm_thoughts
    teacher.corrupt, teacher.negatives, teacher.ncm_thoughts = 0.0, 0, 2
    total_nats, count = 0.0, 0
    level_ce = np.zeros(len(mind.levels))
    ncm_count = 0
    for i in range(0, len(windows), micro):
        w = windows[i:i + micro]
        lesson = teacher.lesson(w)
        toks = lesson["tokens"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, kvs = mind.forward_tokens(toks[:, :-1], return_kvs=True, noisy=False)
            ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), toks[:, 1:].reshape(-1),
                                 reduction="none").view(toks.shape[0], -1)
            real = ~lesson["fill"][:, 1:]
            ce_eval, real_eval = ce[:, LENGTH - 1:], real[:, LENGTH - 1:]
            total_nats += ce_eval[real_eval].sum().item()
            count += int(real_eval.sum())
            for item in lesson["ncm"]:
                outs = mind.forward_concepts(kvs, item["thought_idx"], item["so_far"], noisy=False)
                for lv, (o, tgt) in enumerate(zip(outs, item["targets"])):
                    level_ce[lv] += F.cross_entropy(o.float().reshape(-1, o.shape[-1]), tgt.reshape(-1)).item() * toks.shape[0]
                ncm_count += toks.shape[0]
    teacher.corrupt, teacher.negatives, teacher.ncm_thoughts = corrupt, neg, ncm_t
    mind.train()
    return total_nats / max(count, 1), (level_ce / max(ncm_count, 1)).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--codec", default="codec", help="codec run name under runs/")
    ap.add_argument("--density", type=float, default=2.0)
    ap.add_argument("--compartments", type=int, default=128)
    ap.add_argument("--network", default="connectome", choices=["connectome", "transformer"])
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--hops", type=int, default=10)
    ap.add_argument("--rank", type=int, default=192)
    ap.add_argument("--d-attn", type=int, default=768)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--entry", type=int, default=768)
    ap.add_argument("--pattern-hops", default="3,7")
    ap.add_argument("--winners", type=float, default=0.05)
    ap.add_argument("--claws", type=int, default=6)
    ap.add_argument("--tokens", type=float, default=0, help="fixed piece budget (or safety cap when --target-nats/--patience is set)")
    ap.add_argument("--hours", type=float, default=0, help="fixed GPU hours budget (or safety cap when --target-nats/--patience is set)")
    ap.add_argument("--target-nats", type=float, default=0.0, help="WSD target-loss mode: hold stable LR until val_nats <= target, then cooldown")
    ap.add_argument("--patience", type=int, default=0, help="WSD plateau stopping: trigger cooldown after N val evals without --min-delta gain")
    ap.add_argument("--min-delta", type=float, default=0.005, help="minimum val_nats improvement to reset --patience")
    ap.add_argument("--cooldown-frac", type=float, default=0.12, help="share of stable steps spent in final cosine cooldown")
    ap.add_argument("--min-cooldown", type=int, default=100, help="minimum cooldown steps in WSD target mode")
    ap.add_argument("--cooldown-steps", type=int, default=0, help="explicit cooldown steps in WSD target mode (overrides --cooldown-frac)")
    ap.add_argument("--warmup", type=int, default=200, help="warmup steps in WSD target mode")
    ap.add_argument("--max-tokens", type=float, default=0, help="optional safety cap on tokens in WSD target mode")
    ap.add_argument("--max-hours", type=float, default=0, help="optional safety cap on GPU hours in WSD target mode")
    ap.add_argument("--from-stable", default="", help="branch from another run's pre-cooldown stable.pt (run name or path) to push to a lower target")
    ap.add_argument("--from-weights", default="", help="initialize model weights from an existing checkpoint (run name or path) with a fresh optimizer/schedule")
    ap.add_argument("--corrupt", type=float, default=0.4, help="NCM prefix corruption rate during training")
    ap.add_argument("--snapshots", default="")
    ap.add_argument("--branch-from", default="")
    ap.add_argument("--branch-step", type=int, default=0)
    ap.add_argument("--stop-after", type=float, default=0)
    ap.add_argument("--micro", type=int, default=4, help="stretches per microbatch")
    ap.add_argument("--accumulate", type=int, default=8, help="microbatches per optimizer step (4*8*407 = 13,024 tokens/step)")
    ap.add_argument("--ncm-thoughts", type=int, default=1, help="target thoughts per stretch trained with NCM block-causal concepts")
    ap.add_argument("--negatives", type=int, default=1, help="positive/near-miss pairs per stretch for Mushroom Body rationale")
    ap.add_argument("--ncm-weight", type=float, default=0.45, help="weight of NCM block-causal concept prediction loss")
    ap.add_argument("--rationale-weight", type=float, default=0.25, help="weight of Mushroom Body rationale valence loss")
    ap.add_argument("--full", type=float, default=0.85, help="share of steps using the full synapse set")
    ap.add_argument("--rate", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--checkpoint", action="store_true")
    ap.add_argument("--compile", action="store_true", help="compile hops with torch.compile")
    ap.add_argument("--compile-mode", default="default", choices=["default", "reduce-overhead", "max-autotune"],
                    help="torch.compile mode (reduce-overhead uses CUDA Graphs to eliminate WDDM launch latency)")
    ap.add_argument("--optim", default="adamw", choices=["adamw", "adamw8bit", "adamw4bit", "muon"],
                    help="optimizer (adamw8bit/adamw4bit/muon slash VRAM on 12 GB GPUs)")
    ap.add_argument("--fp8", action="store_true", help="enable Blackwell sm_120 native FP8 Tensor Core linear layers")
    ap.add_argument("--vram-cap", type=float, default=0.0, help="optional GPU VRAM cap fraction (e.g. 0.86 on Windows WDDM)")
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--lessons", default=",".join(str(LESSONS / f"lessons_{i}.rvml") for i in range(5)))
    ap.add_argument("--lesson-test", default=str(LESSONS / "lessons_test.rvml"))
    ap.add_argument("--lesson-share", type=float, default=0.125, help="lesson microbatches per stretch microbatch")
    ap.add_argument("--lesson-batch", type=int, default=4)
    ap.add_argument("--static", action="store_true")
    ap.add_argument("--no-body", action="store_true")
    ap.add_argument("--no-field", action="store_true")
    ap.add_argument("--fly-geometry", action="store_true", help="ablation: keep raw 1x fly geometry instead of human-scaled anatomy")
    ap.add_argument("--cortical-rank", type=int, default=640, help="human regional cortical expansion budget (proportioned by Nerves.cpp lobe mass)")
    a = ap.parse_args()

    free, pids = gpu_free()
    if not free:
        raise SystemExit(f"another process is computing on the GPU ({pids}): one heavy job at a time")
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    codec = load_codec(RUNS / a.codec / "codec.pt")
    ck = out / "mind.pt"
    state = torch.load(ck, weights_only=False) if ck.exists() else None
    if state is None and a.from_stable:
        sp = Path(a.from_stable)
        if not sp.exists():
            sp = RUNS / a.from_stable / "stable.pt"
        state = torch.load(sp, weights_only=False)
        state["settings"] = dict(
            state["settings"],
            name=a.name,
            target_nats=a.target_nats,
            patience=a.patience,
            min_delta=a.min_delta,
            cooldown_frac=a.cooldown_frac,
            min_cooldown=a.min_cooldown,
            cooldown_steps=a.cooldown_steps,
            max_tokens=a.max_tokens,
            max_hours=a.max_hours,
            tokens=a.tokens,
            hours=a.hours,
            from_stable=str(sp),
            snapshots="",
        )
        # Reset WSD schedule back to stable phase so we can push to the new lower target!
        if "wsd" in state:
            state["wsd"]["phase"] = "stable"
            state["wsd"]["cooldown_start"] = None
            state["wsd"]["cooldown_len"] = 0
            state["wsd"]["trigger_reason"] = None
            state["wsd"]["bad_evals"] = 0
    if state is None and a.branch_from:
        state = torch.load(RUNS / a.branch_from / f"snap_{a.branch_step}.pt", weights_only=False)
        state["settings"] = dict(state["settings"], tokens=a.tokens, total_tokens=int(a.tokens),
                                 branched_from=a.branch_from, branch_step=a.branch_step, snapshots="")
    if state:
        config = MindConfig.from_dict(state["config"])
        settings = state["settings"]
    else:
        hops = tuple(int(h) for h in a.pattern_hops.split(",")) if a.density > 0 and a.pattern_hops else ()
        if a.network == "transformer":
            hops = ()
        config = MindConfig(
            hops=a.hops,
            rank=a.rank,
            d_attn=a.d_attn,
            heads=a.heads,
            entry=a.entry,
            read=a.entry,
            pattern_hops=hops,
            pattern=PatternSynapses(density=max(a.density, 0.5), claws=a.claws, winners=a.winners, compartments=a.compartments),
            checkpoint=a.checkpoint,
            network=a.network,
            width=a.width,
            living=not a.static,
            embodied=not a.no_body and not a.static,
            ephaptic=not a.no_field and not a.static,
            human_geometry=not a.fly_geometry,
            cortical_rank=0 if a.fly_geometry else a.cortical_rank,
        )
        settings = vars(a)
    init_weights = None
    if state is None and a.from_weights:
        wp = Path(a.from_weights)
        if not wp.exists():
            wp = RUNS / a.from_weights / "final.pt"
        init_weights = torch.load(wp, weights_only=False, map_location="cpu")
        config = MindConfig.from_dict(init_weights["config"])
        config.checkpoint = a.checkpoint
        settings = vars(a)
        settings["base_tokens"] = int(init_weights.get("cost", {}).get("tokens", 0))
        settings["from_weights"] = str(wp)
    config.checkpoint = a.checkpoint
    configure_rtx5070(vram_cap=settings.get("vram_cap", a.vram_cap))
    torch.manual_seed(1)
    mind = build(config, codec)
    if init_weights is not None:
        mind.load_state_dict(init_weights["model"], strict=True)
    if settings.get("fp8", a.fp8):
        n_fp8 = enable_blackwell_fp8(mind)
        print(f"Blackwell FP8 Tensor Cores enabled on {n_fp8} linear layers", flush=True)
    counts = mind.parameter_counts()
    teacher = Teacher(codec, config.thoughts, ncm_thoughts=settings["ncm_thoughts"], negatives=settings["negatives"],
                      corrupt=settings.get("corrupt", a.corrupt))
    length = config.thoughts * LENGTH
    batches = Batches("train", length, seed=21)
    windows = fixed_windows("val", length, 96)

    wd = settings.get("weight_decay", 0.1)
    opt = make_optimizer(mind, kind=settings.get("optim", a.optim), lr=a.rate, weight_decay=wd)
    cost = Cost()
    rng = np.random.default_rng(31)
    if state:
        mind.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        batches.restore(state["batches"])
        rng.bit_generator.state = state["rng"]
        cost = Cost(state["cost"])

    targets_per_step = settings["micro"] * settings["accumulate"] * (length - 1)
    log = Log(out / "log.jsonl")
    living = mind.body is not None
    if living:
        from .bench.score import OurTokens
        from .body import LessonDraw, lesson_loss, lesson_test
        from .lessons import LessonTeacher, Lessons
        lesson_teacher = LessonTeacher(codec, OurTokens())
        lesson_files = [f for f in settings.get("lessons", a.lessons).split(",") if f and Path(f).exists()]
        if not lesson_files:
            raise SystemExit("no lesson files found for embodied training")
        draws = LessonDraw(lesson_files, np.random.default_rng(41), batch=settings.get("lesson_batch", a.lesson_batch))
        tested = Lessons(settings.get("lesson_test", a.lesson_test))
        lesson_rounds = max(1, int(round(settings.get("lesson_share", a.lesson_share) * settings["accumulate"]))) if settings.get("lesson_share", a.lesson_share) > 0 else 0
        if state and "lesson_rng" in state:
            draws.rng.bit_generator.state = state["lesson_rng"]
    else:
        lesson_rounds = 0

    # Emphasize coarser levels slightly so global concept planning converges sharply first.
    lv_w = torch.tensor([1.5, 1.5, 1.2] + [1.0] * max(0, len(mind.levels) - 3), device="cuda")[:len(mind.levels)]
    lv_w = lv_w / lv_w.sum()

    def lesson_step(backward=True):
        lessons, picks, slot, thinking, share = draws.draw()
        loss, stats = lesson_loss(mind, lesson_teacher, lessons, picks, slot, thinking, share)
        if backward:
            (loss / max(1, settings["accumulate"])).backward()
        return stats

    def micro_step(tokens, lang, held, backward=True):
        lesson = teacher.lesson(tokens)
        toks = lesson["tokens"]
        need_kvs = bool(lesson["ncm"] or lesson["rationale"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if need_kvs:
                logits, kvs = mind.forward_tokens(toks[:, :-1], language=lang, held=held, return_kvs=True)
            else:
                logits = mind.forward_tokens(toks[:, :-1], language=lang, held=held, return_kvs=False)
                kvs = None
            target_tok = toks[:, 1:].masked_fill(lesson["fill"][:, 1:], -100)
            tok_nats = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target_tok.reshape(-1), ignore_index=-100)

            ncm_loss = tok_nats.new_zeros(())
            if lesson["ncm"]:
                for item in lesson["ncm"]:
                    outs = mind.forward_concepts(kvs, item["thought_idx"], item["so_far"], language=lang, held=held)
                    ncm_loss = ncm_loss + sum(
                        lv_w[lv] * F.cross_entropy(o.float().reshape(-1, o.shape[-1]), t.reshape(-1))
                        for lv, (o, t) in enumerate(zip(outs, item["targets"]))
                    )
                ncm_loss = ncm_loss / len(lesson["ncm"])

            rat_loss = tok_nats.new_zeros(())
            rat_right = tok_nats.new_zeros(())
            if lesson["rationale"]:
                n_pairs = 0
                for pair in lesson["rationale"]:
                    pl = pair["thought_idx"] * LENGTH
                    # Batch positive + negative candidates in ONE forward pass (2x faster!)
                    cat_tok = torch.cat([pair["pos_tokens"], pair["neg_tokens"]], dim=0)
                    cat_lat = torch.cat([pair["pos_latent"], pair["neg_latent"]], dim=0)
                    cat_kvs = [(torch.cat([k, k], dim=0), torch.cat([v, v], dim=0)) for k, v in kvs]
                    v_both = mind.judge_candidates(cat_kvs, pl, cat_tok, cat_lat, language=lang, held=held).float()
                    b_cur = pair["pos_tokens"].shape[0]
                    v_pos, v_neg = v_both[:b_cur], v_both[b_cur:]
                    pos_bce = F.binary_cross_entropy_with_logits(v_pos, torch.ones_like(v_pos))
                    valid = pair["neg_valid"]
                    if valid.any():
                        neg_bce = F.binary_cross_entropy_with_logits(v_neg[valid], torch.zeros_like(v_neg[valid]))
                        # Pairwise margin ranking cancels context-level bias and directly separates pos > neg
                        pair_rank = F.softplus(-(v_pos[valid] - v_neg[valid])).mean()
                        rat_loss = rat_loss + 0.5 * (0.5 * (pos_bce + neg_bce)) + 0.5 * pair_rank
                        rat_right = rat_right + (v_pos[valid] > v_neg[valid]).float().mean()
                    else:
                        rat_loss = rat_loss + pos_bce
                        rat_right = rat_right + (v_pos > 0).float().mean()
                    n_pairs += 1
                rat_loss = rat_loss / n_pairs
                rat_right = rat_right / n_pairs

            loss = tok_nats + settings["ncm_weight"] * ncm_loss + settings["rationale_weight"] * rat_loss
        if backward:
            (loss / settings["accumulate"]).backward()
        return tok_nats.detach(), ncm_loss.detach(), rat_loss.detach(), rat_right.detach()

    if not state or "flops_per_step" not in state:
        flops_one = measure_flops(lambda: micro_step(batches.take(1), 1.0, 1.0))
        mind.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        flops_per_step = flops_one * settings["micro"] * settings["accumulate"]
        if living and lesson_rounds:
            draws.thinking, keep = 0.5, draws.thinking
            flops_lesson = measure_flops(lambda: lesson_step())
            draws.thinking = keep
            mind.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            flops_per_step += flops_lesson * lesson_rounds
    else:
        flops_per_step = state["flops_per_step"]

    if a.compile:
        mind.compile_hops(mode=settings.get("compile_mode", a.compile_mode))

    target_nats = float(settings.get("target_nats", 0.0) or 0.0)
    patience = int(settings.get("patience", 0) or 0)
    target_mode = target_nats > 0.0 or patience > 0
    max_tokens = float(settings.get("max_tokens", 0) or settings.get("tokens", 0) or 0)
    max_hours = float(settings.get("max_hours", 0) or settings.get("hours", 0) or 0)

    if target_mode:
        sched = TargetSchedule(
            peak=settings.get("rate", a.rate),
            warmup=settings.get("warmup", a.warmup),
            floor=0.05,
            cooldown_frac=settings.get("cooldown_frac", a.cooldown_frac),
            min_cooldown=settings.get("min_cooldown", a.min_cooldown),
            cooldown_steps=settings.get("cooldown_steps", a.cooldown_steps),
        )
        if state and "wsd" in state:
            sched.restore(state["wsd"])
        total_steps = None
        cap_desc = []
        if target_nats > 0:
            cap_desc.append(f"target_nats<={target_nats:.3f}")
        if patience > 0:
            cap_desc.append(f"patience={patience}")
        if max_tokens > 0:
            cap_desc.append(f"max_tokens={max_tokens / 1e6:.1f}M")
        if max_hours > 0:
            cap_desc.append(f"max_hours={max_hours:.1f}h")
        print(f"WSD target-loss mode: {', '.join(cap_desc)}", flush=True)
    else:
        total_tokens = settings.get("total_tokens") or settings["tokens"]
        if not total_tokens:
            if not settings.get("hours"):
                raise SystemExit("pass --target-nats / --patience, or --tokens / --hours")
            t0 = time.time()
            for i in range(4):
                for _ in range(settings["accumulate"]):
                    micro_step(batches.take(settings["micro"]), 1.0, 1.0)
                for _ in range(lesson_rounds):
                    lesson_step()
                mind.zero_grad(set_to_none=True)
                if i == 0:
                    torch.cuda.synchronize()
                    t0 = time.time()
            torch.cuda.synchronize()
            per_step = (time.time() - t0) / 3
            total_tokens = int(settings["hours"] * 3600 / per_step * targets_per_step)
            print(f"{per_step:.2f} s a step: {total_tokens / 1e6:.1f} M pieces in {settings['hours']} h", flush=True)
        settings["total_tokens"] = total_tokens
        total_steps = max(1, int(total_tokens // targets_per_step))
        sched = Schedule(settings.get("rate", a.rate), total_steps, warmup=min(200, max(10, total_steps // 10)))

    if not state:
        (out / "config.json").write_text(json.dumps({
            "mind": config.to_dict(), "settings": settings, "parameters": counts,
            "flops_per_step": flops_per_step, "targets_per_step": targets_per_step, "codec": a.codec,
        }, indent=2))
        print(json.dumps(counts), flush=True)

    snapshots = {int(x) for x in (settings.get("snapshots") or "").split(",") if x}
    meter = PowerMeter()
    joules0 = meter.joules
    began = last = last_save = time.time()
    bpt = data.meta()["splits"]["train"]["tokens"] / data.meta()["splits"]["train"]["bytes"]
    best_val = sched.best_val if target_mode else float("inf")

    def checkpoint_now(path=None):
        extra = {}
        if living:
            extra["lesson_rng"] = draws.rng.bit_generator.state
        if target_mode:
            extra["wsd"] = sched.state()
        save(path or ck, model=mind.clean_state_dict(), opt=opt.state_dict(), batches=batches.state(),
             rng=rng.bit_generator.state, cost=cost.state(), config=config.to_dict(), settings=settings,
             flops_per_step=flops_per_step, **extra)

    def save_weights(path):
        save(path, model=mind.clean_state_dict(), config=config.to_dict(), cost=cost.state(),
             settings=settings, flops_per_step=flops_per_step, parameters=counts,
             **({"wsd": sched.state()} if target_mode else {}))

    def should_continue():
        if target_mode:
            return not sched.finished(cost.steps)
        return cost.steps < total_steps

    while should_continue():
        if a.stop_after and time.time() - began > a.stop_after * 60:
            break
        set_optimizer_lr(opt, sched(cost.steps))
        lang, held = draw_person(rng, settings["full"])
        sums = np.zeros(4)
        for _ in range(settings["accumulate"]):
            nats, ncm_l, rat, right = micro_step(batches.take(settings["micro"]), lang, held)
            sums += np.array([nats.item(), ncm_l.item(), rat.item(), right.item()])
        lessons_now = {}
        for _ in range(lesson_rounds):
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

        # Safety caps in WSD target-loss mode trigger clean cooldown rather than hard-stopping unannealed.
        if target_mode and sched.phase == "stable":
            if max_tokens > 0 and cost.tokens >= max_tokens:
                if sched.start_cooldown(cost.steps, f"max_tokens({cost.tokens / 1e6:.1f}M)"):
                    checkpoint_now(out / "stable.pt")
                    print(f"cooldown triggered at step {cost.steps}: {sched.trigger_reason} ({sched.cooldown_len} steps)", flush=True)
            elif max_hours > 0 and (cost.seconds / 3600.0) >= max_hours:
                if sched.start_cooldown(cost.steps, f"max_hours({cost.seconds / 3600.0:.2f}h)"):
                    checkpoint_now(out / "stable.pt")
                    print(f"cooldown triggered at step {cost.steps}: {sched.trigger_reason} ({sched.cooldown_len} steps)", flush=True)

        if cost.steps % 10 == 0:
            extra_log = {"phase": sched.phase} if target_mode else {}
            log.write(
                step=cost.steps, nats=sums[0], bits_per_byte=sums[0] / math.log(2) * bpt,
                ncm_ce=sums[1], rationale=sums[2], rationale_right=sums[3],
                language=lang, held=held, lr=sched(cost.steps),
                **{k: (np.mean(v, 0).tolist() if isinstance(v[0], list) else float(np.mean(v))) for k, v in lessons_now.items()},
                gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                **extra_log,
                **cost.summary(),
            )
            torch.cuda.reset_peak_memory_stats()

        at_end = (sched.finished(cost.steps) if target_mode else cost.steps == total_steps)
        if cost.steps % settings["val_every"] == 0 or at_end:
            v, lv = validate(mind, teacher, windows, micro=min(4, settings["micro"]))
            if v < best_val:
                best_val = v
                save_weights(out / "best.pt")
            triggered = False
            if target_mode:
                triggered = sched.observe_val(
                    cost.steps, v,
                    target_nats=target_nats,
                    patience=patience,
                    min_delta=settings.get("min_delta", a.min_delta),
                )
            extra_val = {"phase": sched.phase, "best_val": best_val} if target_mode else {}
            log.write(step=cost.steps, val_nats=v, val_levels=[round(x, 3) for x in lv],
                      **(lesson_test(mind, lesson_teacher, tested) if living else {}),
                      **extra_val, **cost.summary())
            if triggered:
                checkpoint_now(out / "stable.pt")
                print(f"cooldown triggered at step {cost.steps}: {sched.trigger_reason} ({sched.cooldown_len} steps)", flush=True)

        if cost.steps in snapshots:
            checkpoint_now(out / f"snap_{cost.steps}.pt")
        if now - last_save > 20 * 60:
            checkpoint_now()
            last_save = now
    meter.stop()
    checkpoint_now()
    done = sched.finished(cost.steps) if target_mode else (cost.steps >= total_steps)
    if done:
        save_weights(out / "final.pt")
        print("done", json.dumps(cost.summary()), flush=True)


if __name__ == "__main__":
    main()
