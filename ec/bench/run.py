"""Runs the whole benchmark on one model and writes its results (runs/<name>/bench.json, or
results/<model>.json for an open one).

    python -m ec.bench.run --mind ec16                 # an Embodied Connectome run
    python -m ec.bench.run --transformer tf_hours      # a transformer run
    python -m ec.bench.run --open HuggingFaceTB/SmolLM2-135M

Parts (--parts): bits (held-out bits a byte), tasks (pattern, discrimination, reasoning),
lambada, creativity (generations; their judging is `--judge`, a separate pass), people (the
Embodied Connectome across the bell curve of synapse sets).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .. import data
from ..codec import LENGTH
from ..run import ROOT, RUNS, fixed_windows, gpu_free
from . import creativity as cr
from . import tasks as T
from .generate import Imagining, Sampling
from .score import MindScorer, OurTokens, TokenScorer, accuracy

RESULTS = ROOT / "results"
DEV_SHARE = 0.25          # of each task's items: where rationale's weight is set (the rest scores)


def split(items):
    """Each task's items: a quarter to set rationale's weight on, the rest to score on (the
    same split for every model)."""
    dev, test = [], []
    by_task = {}
    for it in items:
        by_task.setdefault(it["task"], []).append(it)
    for task, its in by_task.items():
        rng = np.random.default_rng(sum(map(ord, task)))
        order = rng.permutation(len(its))
        cut = int(len(its) * DEV_SHARE)
        dev += [its[i] for i in order[:cut]]
        test += [its[i] for i in order[cut:]]
    return dev, test


def score_items(scorer, items):
    """Score items task-by-task so per-task Mushroom Body valence thresholds work cleanly."""
    out = [None] * sum(len(it["candidates"]) for it in items)
    by_task = {}
    at = 0
    for it in items:
        k = len(it["candidates"])
        by_task.setdefault(it["task"], []).append((at, it["candidates"]))
        at += k
    for task, entries in by_task.items():
        pairs = [tuple(c) for _, cands in entries for c in cands]
        scored = scorer.candidates(pairs)
        pos = 0
        for start, cands in entries:
            n = len(cands)
            out[start:start + n] = scored[pos:pos + n]
            pos += n
    return out


def task_results(items, scored, rationale=False):
    """Accuracies by task (by each task's own rule), and with the rationale's valence."""
    out = {}
    at = 0
    by_task = {}
    for it in items:
        k = len(it["candidates"])
        by_task.setdefault(it["task"], ([], []))
        by_task[it["task"]][0].append(it)
        by_task[it["task"]][1].extend(scored[at:at + k])
        at += k
    for task, (its, sc) in by_task.items():
        out[task] = {"items": len(its), "accuracy": accuracy(its, sc), "accuracy_raw": accuracy(its, sc, "raw"), "accuracy_norm": accuracy(its, sc, "norm")}
    return out


def with_rationale(items, scored, weight):
    """Scores with the valence weighed in: S/bytes or S (the task's rule) minus weight x valence
    (in the task's own unit: per byte for norm tasks)."""
    out, at = [], 0
    for it in items:
        k = len(it["candidates"])
        for s, b, v in scored[at:at + k]:
            if it["rule"] == "norm":
                out.append((s - weight * v * max(b, 1), b, v))
            else:
                out.append((s - weight * v, b, v))
        at += k
    return out


def valence_only(items, scored):
    return [(-v, b, v) for (s, b, v) in scored]


def rationale_weight(dev, dev_scored):
    """The weight of valence that does best on the dev quarter (per task)."""
    grid = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    best = {}
    by_task = {}
    at = 0
    for it in dev:
        k = len(it["candidates"])
        by_task.setdefault(it["task"], ([], []))
        by_task[it["task"]][0].append(it)
        by_task[it["task"]][1].extend(dev_scored[at:at + k])
        at += k
    for task, (its, sc) in by_task.items():
        best[task] = max(grid, key=lambda w: (accuracy(its, with_rationale(its, sc, w)), -w))
    return best


def load_mind(name):
    from ..mind import ConnectomeMind, MindConfig
    from ..plan import Plan
    from ..teach import Teacher, load_codec
    from ..train_mind import CONNECTOME, PLAN
    s = torch.load(RUNS / name / "final.pt", weights_only=False, map_location="cpu")
    codec_name = s.get("settings", {}).get("codec", "codec")
    codec = load_codec(RUNS / codec_name / "codec.pt")
    config = MindConfig.from_dict(s["config"])
    config.checkpoint = False
    mind = ConnectomeMind(Plan(PLAN, CONNECTOME), codec.vocab, codec.latent, codec.codes, config, levels=codec.levels)
    mind.load_state_dict(s["model"])
    mind = mind.cuda().eval()
    return mind, codec, Teacher(codec, config.thoughts, ncm_thoughts=0, negatives=0, corrupt=0.0), s


def load_transformer(name):
    from ..transformer import Transformer, TransformerConfig
    p = RUNS / name / "final.pt"
    if not p.exists():
        p = RUNS / name / "model.pt"
    s = torch.load(p, weights_only=False, map_location="cpu")
    model = Transformer(TransformerConfig(**s["config"]))
    model.load_state_dict(s["model"])
    return model.cuda().eval(), s


class OpenModel:
    def __init__(self, repo):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).cuda().eval()
        self.end = self.tok.eos_token_id

    def encode(self, text):
        return self.tok(text, add_special_tokens=False).input_ids if text else []

    def logits(self, ids):
        return self.model(input_ids=ids).logits

    def bytes_of(self, ids):
        return len(self.tok.decode(ids).encode("utf-8"))


def open_stream_bits(om, windows, ours):
    """Held-out windows as text for an open model: thought 0 as what is before, thoughts 1..16 scored;
    our end pieces become its end-of-text."""
    nats, nbytes = 0.0, 0
    for w in windows:
        w = list(map(int, w))
        fill = data.fill_mask(torch.tensor(w)).tolist()

        def segs(ids, fills):
            out, cur = [], []
            for p, f in zip(ids, fills):
                if f:
                    continue
                if p == ours.end:
                    out.append((ours.decode(cur), True))
                    cur = []
                else:
                    cur.append(p)
            if cur:
                out.append((ours.decode(cur), False))
            return out

        def to_ids(parts):
            ids = []
            for text, ended in parts:
                ids += om.encode(text)
                if ended:
                    ids.append(om.end)
            return ids

        head = [om.end] + to_ids(segs(w[:LENGTH], fill[:LENGTH]))
        tail_parts = segs(w[LENGTH:], fill[LENGTH:])
        tail = to_ids(tail_parts)
        ids = torch.tensor([head + tail]).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = om.logits(ids[:, :-1]).float()
        nll = torch.nn.functional.cross_entropy(logits[0], ids[0, 1:], reduction="none")
        nats += float(nll[len(head) - 1:].sum())
        nbytes += sum(len(t.encode("utf-8")) for t, _ in tail_parts)
    return nats, nbytes


def limited(items, limit):
    """At most `limit` items of each task, in their order (all of them when limit is 0)."""
    if not limit:
        return items
    seen, out = {}, []
    for it in items:
        if seen.get(it["task"], 0) < limit:
            seen[it["task"]] = seen.get(it["task"], 0) + 1
            out.append(it)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mind", default="")
    ap.add_argument("--transformer", default="")
    ap.add_argument("--open", default="")
    ap.add_argument("--parts", default="bits,tasks,lambada,creativity,people")
    ap.add_argument("--judge", action="store_true", help="judge the creativity generations already written by every model")
    ap.add_argument("--windows", type=int, default=400)
    ap.add_argument("--creativity-prompts", type=int, default=150)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="at most this many items of each task (a quick check of the whole pipeline)")
    ap.add_argument("--tag", default="", help="written as results/<model><tag>.json")
    a = ap.parse_args()
    free, pids = gpu_free()
    if not free:
        raise SystemExit(f"another process is computing on the GPU ({pids})")
    RESULTS.mkdir(exist_ok=True)
    if a.judge:
        judge_all()
        return
    parts = set(a.parts.split(","))
    ours = OurTokens()
    name = (a.mind or a.transformer or a.open.split("/")[-1]) + a.tag
    out_path = RESULTS / f"{name}.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    res["model"] = name
    t_start = time.time()
    if a.mind:
        mind, codec, teacher, saved = load_mind(a.mind)
        res["kind"] = "embodied_connectome"
        res["parameters"] = saved["parameters"]
        res["training"] = {"gpu_hours": saved["cost"]["seconds"] / 3600, "energy_kwh": saved["cost"]["joules"] / 3.6e6,
                           "pflops": saved["cost"]["flops"] / 1e15, "tokens": saved["cost"]["tokens"], "settings": saved["settings"]}
        res["pattern"] = saved["config"]["pattern"] | {"pattern_hops": saved["config"]["pattern_hops"]}
        scorer = MindScorer(mind, teacher, ours)
    elif a.transformer:
        model, saved = load_transformer(a.transformer)
        cfg_json = json.loads((RUNS / a.transformer / "config.json").read_text()) if (RUNS / a.transformer / "config.json").exists() else {}
        res["kind"] = "transformer"
        res["parameters"] = saved.get("parameters") or cfg_json.get("parameters", {"total": sum(p.numel() for p in model.parameters())})
        res["training"] = {"gpu_hours": saved["cost"]["seconds"] / 3600, "energy_kwh": saved["cost"]["joules"] / 3.6e6,
                           "pflops": saved["cost"]["flops"] / 1e15, "tokens": saved["cost"]["tokens"], "settings": saved["settings"]}
        scorer = TokenScorer(model, ours.encode, ours.end, ours.bytes_of, window=17 * LENGTH)
    else:
        om = OpenModel(a.open)
        res["kind"] = "open"
        res["parameters"] = {"total": sum(p.numel() for p in om.model.parameters())}
        scorer = TokenScorer(om.logits, om.encode, om.end, om.bytes_of, window=None, bos_layout=False, batch_tokens=8192)

    def save():
        out_path.write_text(json.dumps(res, indent=1))

    if "bits" in parts:
        t0 = time.time()
        windows = fixed_windows("val", 17 * LENGTH, a.windows, seed=77)
        if a.mind:
            nats, nbytes = scorer.stream_bits(windows.tolist())
        elif a.transformer:
            nll = scorer.piece_nats([list(map(int, w)) for w in windows], None)
            nats, nbytes = 0.0, 0
            for w, n in zip(windows.tolist(), nll):
                fill = data.fill_mask(torch.tensor(w)).tolist()
                keep = [p for p in range(LENGTH, len(w)) if not fill[p]]
                nats += float(np.nansum([n[p] for p in keep]))
                nbytes += ours.bytes_of([w[p] for p in keep])
        else:
            nats, nbytes = open_stream_bits(om, windows.tolist(), ours)
        res["bits_per_byte"] = nats / math.log(2) / nbytes
        res["bits_seconds"] = time.time() - t0
        print("bits per byte", res["bits_per_byte"], flush=True)
        save()
    if "tasks" in parts:
        items = limited(T.load("pattern") + T.load("blimp") + T.load("corpus_near_miss") + T.load("reasoning"), a.limit)
        dev, test = split(items)
        t0 = time.time()
        test_scored = score_items(scorer, test)
        res["tasks"] = task_results(test, test_scored)
        if a.mind:
            dev_scored = score_items(scorer, dev)
            w = rationale_weight(dev, dev_scored)
            at = 0
            per_task = {}
            for it in test:
                k = len(it["candidates"])
                per_task.setdefault(it["task"], ([], []))
                per_task[it["task"]][0].append(it)
                per_task[it["task"]][1].extend(test_scored[at:at + k])
                at += k
            for task, (its, sc) in per_task.items():
                res["tasks"][task]["rationale_weight"] = w[task]
                res["tasks"][task]["accuracy_with_rationale"] = accuracy(its, with_rationale(its, sc, w[task]))
                res["tasks"][task]["accuracy_rationale_only"] = accuracy(its, valence_only(its, sc))
        res["tasks_seconds"] = time.time() - t0
        for task, r in res["tasks"].items():
            print(task, json.dumps(r), flush=True)
        save()
    if "lambada" in parts:
        items = limited(T.load("lambada"), a.limit)
        sc = scorer.candidates([(it["context"], it["word"]) for it in items])
        res["lambada_nats_per_word"] = float(np.mean([s for s, _, _ in sc]))
        print("lambada", res["lambada_nats_per_word"], flush=True)
        save()
    if "creativity" in parts:
        t0 = time.time()
        ps = cr.prompts(a.creativity_prompts)
        gens = []
        if a.mind:
            imag = Imagining(mind, codec, ours.end)
            modes = {"plain": dict(mode="plain"), "creative": dict(mode="creative", creativity=0.5, rationale=5),
                     "very_creative": dict(mode="creative", creativity=0.9, rationale=8)}
            for mode, kw in modes.items():
                breaches = 0
                for i, (p, ref) in enumerate(ps):
                    ctx = torch.tensor([ours.end] * LENGTH + list(p)).view(-1, LENGTH)
                    conts = []
                    for k in range(a.samples):
                        pieces, b = imag.continue_text(ctx, 2, seed=1000 * i + k, **kw)
                        breaches += b
                        conts.append(ours.decode([t for t in pieces.tolist() if t != ours.end]))
                    gens.append({"mode": mode, "prompt": ours.decode(p), "reference": ours.decode(ref), "conts": conts})
                res.setdefault("creativity_breaches", {})[mode] = breaches / (len(ps) * a.samples * 2)
        else:
            if a.transformer:
                samp = Sampling(model, ours.end)
                enc, dec, end = (lambda t: torch.tensor([ours.end] * LENGTH + list(t))), ours.decode, ours.end
            else:
                samp = Sampling(om.logits, om.end)
                enc, dec, end = (lambda t: torch.tensor([om.end] + om.encode(ours.decode(t)))), (lambda ids: om.tok.decode(ids)), om.end
            for mode in ("plain", "best_of_5"):
                for i, (p, ref) in enumerate(ps):
                    conts = []
                    for k in range(a.samples):
                        if mode == "plain":
                            out, _ = samp.continue_text(enc(p), 2 * LENGTH, 1, seed=1000 * i + k)
                            seq = out[0].tolist()
                        else:
                            out, own = samp.continue_text(enc(p), 2 * LENGTH, 5, seed=1000 * i + k)
                            lengths = (out != end).sum(1).clamp_min(1)
                            seq = out[int((own / lengths).argmin())].tolist()
                        conts.append(dec([t for t in seq if t != end]))
                    gens.append({"mode": mode, "prompt": ours.decode(p), "reference": ours.decode(ref), "conts": conts})
        (RESULTS / f"{name}.generations.json").write_text(json.dumps(gens, indent=1))
        res["creativity_seconds"] = time.time() - t0
        save()
    if "people" in parts and a.mind:
        # The bell curve: held-out bits a byte and pattern accuracy at synapse sets drawn for IQs.
        from ..pattern import pattern_synapses_of
        people = []
        windows = fixed_windows("val", 17 * LENGTH, 120, seed=78)
        pitems = limited(T.load("pattern"), a.limit)
        for iq in (70, 85, 100, 115, 130, 145):
            z = (iq - 100) / 15
            lang = float(np.clip(0.62 + 0.11 * z, 0.3, 1.0))
            held = float(np.clip(0.45 + 0.16 * z, 0.05, 1.0))
            sc = MindScorer(mind, teacher, ours, language=lang, held=held)
            nats, nbytes = sc.stream_bits(windows.tolist())
            pr = task_results(pitems, score_items(sc, pitems))
            people.append({"iq": iq, "language": lang, "held": held, "bits_per_byte": nats / math.log(2) / nbytes,
                           "pattern_accuracy": float(np.mean([r["accuracy"] for r in pr.values()]))})
            print(people[-1], flush=True)
        sc = MindScorer(mind, teacher, ours, 1.0, 1.0)
        nats, nbytes = sc.stream_bits(windows.tolist())
        pr = task_results(pitems, score_items(sc, pitems))
        people.append({"iq": "whole set", "language": 1.0, "held": 1.0, "bits_per_byte": nats / math.log(2) / nbytes,
                       "pattern_accuracy": float(np.mean([r["accuracy"] for r in pr.values()]))})
        res["people"] = people
        save()
    res["bench_seconds"] = res.get("bench_seconds", 0) + time.time() - t_start
    save()


def judge_all():
    """Judges every model's generations with one judge, and measures them."""
    judge = cr.Judge()
    index = cr.training_index(RESULTS / "train_4grams.npy")
    for path in sorted(RESULTS.glob("*.generations.json")):
        gens = json.loads(path.read_text())
        ref_cache = {}
        for g in gens:
            if g["reference"] not in ref_cache:
                ref_cache[g["reference"]] = judge.nats_per_byte(g["prompt"], [g["reference"]])[0]
            g["reference_judge"] = ref_cache[g["reference"]]
            g["judge"] = judge.nats_per_byte(g["prompt"], g["conts"])
        path.write_text(json.dumps(gens, indent=1))
        name = path.name.replace(".generations.json", "")
        res_path = RESULTS / f"{name}.json"
        res = json.loads(res_path.read_text())
        res["creativity"] = {}
        for mode in sorted({g["mode"] for g in gens}):
            res["creativity"][mode] = cr.measure([g for g in gens if g["mode"] == mode], index)
            print(name, mode, json.dumps(res["creativity"][mode]), flush=True)
        res_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
