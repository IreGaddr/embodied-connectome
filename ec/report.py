"""Gathers every model's results and every run's training log into results/summary.json and
results/report.md: the hypothesis's answer, task by task, with what each model cost to train.

    python -m ec.report
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"

GROUPS = {
    "pattern": ["pattern_letters", "pattern_numbers", "pattern_motifs", "pattern_induction", "pattern_analogy"],
    "discrimination": ["blimp", "corpus_near_miss"],
    "reasoning": ["arc_easy", "arc_challenge", "piqa", "hellaswag", "winogrande", "sciq", "openbookqa"],
}
CHANCE = {"pattern_letters": 0.25, "pattern_numbers": 0.25, "pattern_motifs": 0.25, "pattern_induction": 0.25, "pattern_analogy": 0.25,
          "blimp": 0.5, "corpus_near_miss": 0.25, "arc_easy": 0.25, "arc_challenge": 0.25, "piqa": 0.5, "hellaswag": 0.25,
          "winogrande": 0.5, "sciq": 0.25, "openbookqa": 0.25}

# The models, in the report's order, with what they are.
MODELS = [
    ("ec_human_v3_ncm", "Human-Scaled Embodied Connectome v3 + NCM Polish (129 M tok, matched to TF)"),
    ("ec_human_v3", "Human-Scaled Embodied Connectome v3 (114 M tok, 1.45 kg human 3D + Ragnavoxel)"),
    ("ec_human_full", "Human-Scaled Embodied Connectome (1.45 kg human 3D geometry + NCM + Ragnavoxel)"),
    ("ec_human_6m", "Human-Scaled Embodied Connectome (6.5 M verification run)"),
    ("ec_v2_full", "Embodied Connectome v2 (fly geometry + fixed NCM + biophysics)"),
    ("ec_mind", "Embodied Connectome, living and embodied, verbatim memory"),
    ("ec_live", "Embodied Connectome, living and embodied (old setup)"),
    ("ec16", "Embodied Connectome before its cells lived (old static hops)"),
    ("tf_tokens", "Transformer 219 M, same pieces as the Connectome"),
    ("tf_hours", "Transformer 219 M, same GPU hours as the Connectome"),
    ("SmolLM2-135M", "SmolLM2-135M (open, 2 T pieces)"),
    ("SmolLM2-360M", "SmolLM2-360M (open, 4 T pieces)"),
]
ABLATION = [("ec0_20m", 0), ("ec1_20m", 1), ("ec4_20m", 4), ("ec16_20m", 16)]
ABLATION_TF = "tf_20m"
# What each part of the living mind adds, all at 15 M (or legacy 20 M) pieces.
PARTS = [
    ("abl_full_15m", "Full Human Embodied Connectome (15 M: living + human 3D + ephaptic + body)"),
    ("abl_nobody_15m", "- Ragnavoxel Body (15 M: living + human 3D + ephaptic, text-only)"),
    ("abl_nofield_15m", "- 3D Human Ephaptic Field (15 M: living + human 3D, no field/body)"),
    ("abl_flygeo_15m", "- Human Geometry & Cortical Expansion (15 M: raw 1x fly geometry, no body)"),
    ("abl_static_15m", "- Living Conductance Membranes (15 M: static RMSNorm+GELU hops, human cortex)"),
    ("tf_15m", "Pure Transformer 219 M (15 M matched tokens)"),
    ("ec_mind_20m", "living, embodied, field"),
    ("ec_nofield_20m", "living, embodied, no field"),
    ("ec_nobody_20m", "living, no body"),
    ("ec_static_20m", "static hops (no membrane)"),
    ("ncm_tfm_20m", "the same mind with standard transformer blocks for the hops, verbatim memory"),
    ("ncm_tfs_20m", "transformer blocks for the hops, memory of concepts alone"),
    ("tf_20m", "token transformer 219 M"),
    ("ec16_20m", "static hops, pieces given from the codes (the first objective)"),
    ("ncm_tf_20m", "transformer blocks, pieces given from the codes (the first objective)"),
]


def load(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def group_scores(res, key="accuracy"):
    out = {}
    for g, tasks in GROUPS.items():
        accs = [res["tasks"][t][key] for t in tasks if t in res.get("tasks", {}) and key in res["tasks"][t]]
        # above chance, averaged: each task's share of the way from chance to all right
        lift = [(res["tasks"][t][key] - CHANCE[t]) / (1 - CHANCE[t]) for t in tasks if t in res.get("tasks", {}) and key in res["tasks"][t]]
        out[g] = {"accuracy": float(np.mean(accs)) if accs else None, "above_chance": float(np.mean(lift)) if lift else None}
    return out


def curve(run, key="val_nats"):
    p = RUNS / run / "log.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return [{"tokens": r["tokens"], "gpu_hours": r["gpu_hours"], "pflops": r["pflops"], key: r[key]} for r in rows if key in r]


def main():
    meta = json.loads((ROOT / "data" / "corpus" / "meta.json").read_text())
    bytes_per_token = meta["splits"]["val"]["bytes"] / meta["splits"]["val"]["tokens"]
    summary = {"models": [], "ablation": [], "parts": [], "lessons": {}, "curves": {}, "people": None}
    for name, label in MODELS:
        res = load(name)
        if res is None:
            continue
        row = {"name": name, "label": label, "kind": res.get("kind"), "parameters": res.get("parameters"),
               "training": res.get("training"), "bits_per_byte": res.get("bits_per_byte"), "lambada_nats_per_word": res.get("lambada_nats_per_word"),
               "tasks": res.get("tasks"), "groups": group_scores(res), "creativity": res.get("creativity"),
               "creativity_breaches": res.get("creativity_breaches")}
        if res.get("kind") == "embodied_connectome":
            row["groups_with_rationale"] = group_scores(res, "accuracy_with_rationale")
            row["groups_rationale_only"] = group_scores(res, "accuracy_rationale_only")
            summary["people"] = res.get("people")
            row["pattern"] = res.get("pattern")
        summary["models"].append(row)
    for name, density in ABLATION + [(ABLATION_TF, None)]:
        res = load(name)
        if res is None:
            continue
        summary["ablation"].append({"name": name, "density": density, "bits_per_byte": res.get("bits_per_byte"), "groups": group_scores(res),
                                    "training": res.get("training"), "parameters": res.get("parameters"),
                                    "tasks": res.get("tasks")})
    for name, label in PARTS:
        res = load(name)
        if res is None:
            continue
        summary["parts"].append({"name": name, "label": label, "bits_per_byte": res.get("bits_per_byte"), "groups": group_scores(res),
                                 "training": res.get("training"), "parameters": res.get("parameters"), "tasks": res.get("tasks")})
    for run in ["ec_human_v3_ncm", "ec_human_v3", "ec_human_full", "abl_full_15m", "ec_human_6m", "ec_v2_full", "ec_mind", "ec_live", "ec_mind_20m", "ec_nofield_20m"]:
        p = RUNS / run / "log.jsonl"
        if p.exists():
            rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
            tests = [r for r in rows if "lesson_test_nats" in r]
            if tests:
                summary["lessons"][run] = tests[-1]
    for run in ["ec_human_v3", "ec_human_full", "ec_human_6m", "ec_v2_full", "ec_mind", "ncm_tfm_20m", "ec_mind_20m", "ec_live", "ec_nofield_20m", "ec_nobody_20m", "ec_static_20m", "ncm_tfs_20m", "ncm_tf_20m", "ec16", "tf_hours", "tf_tokens", "ec0_20m", "ec1_20m", "ec4_20m", "ec16_20m", "tf_20m"]:
        c = curve(run)
        if c:
            # held-out nats a piece -> bits a byte (the same pieces for every one of our runs)
            summary["curves"][run] = [dict(r, bits_per_byte=r["val_nats"] / math.log(2) / bytes_per_token) for r in c]
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))
    lines = ["# Embodied Connectome against a traditional LLM", ""]
    lines.append("| Model | Params | Pieces taught | GPU h | kWh | Bits/byte | Pattern | Discrimination | Reasoning |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for m in summary["models"]:
        t = m["training"] or {}
        g = m["groups"]
        lines.append(f"| {m['label']} | {m['parameters']['total'] / 1e6:.0f} M | {t.get('tokens', 0) / 1e6:.0f} M | {t.get('gpu_hours', float('nan')):.1f} | "
                     f"{t.get('energy_kwh', float('nan')):.2f} | {m['bits_per_byte'] or float('nan'):.3f} | "
                     f"{100 * (g['pattern']['accuracy'] or 0):.1f} % | {100 * (g['discrimination']['accuracy'] or 0):.1f} % | {100 * (g['reasoning']['accuracy'] or 0):.1f} % |")
    if summary["parts"]:
        lines += ["", "## What each part of the living mind adds (20 M pieces each)", "",
                  "| Mind | Bits/byte | Pattern | Discrimination | Reasoning | GPU h |", "|---|---|---|---|---|---|"]
        for m in summary["parts"]:
            g = m["groups"]
            t = m["training"] or {}
            lines.append(f"| {m['label']} | {m['bits_per_byte'] or float('nan'):.3f} | {100 * (g['pattern']['accuracy'] or 0):.1f} % | "
                         f"{100 * (g['discrimination']['accuracy'] or 0):.1f} % | {100 * (g['reasoning']['accuracy'] or 0):.1f} % | {t.get('gpu_hours', float('nan')):.1f} |")
    if summary["lessons"]:
        lines += ["", "## Living in Ragnavoxel (lessons it never saw)", "",
                  "| Run | Thought nats/piece | Says it right | Muscle effort error | Brain motor error |", "|---|---|---|---|---|"]
        for run, r in summary["lessons"].items():
            lines.append(f"| {run} | {r['lesson_test_nats']:.3f} | {100 * r['said_right']:.1f} % | {r['effort_error']:.4f} | {r['motor_error']:.4f} |")
    (RESULTS / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
