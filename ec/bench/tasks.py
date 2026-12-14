"""The benchmark's items, every task as one shape: an item has candidates, each a (context,
continuation) pair of texts, and the index of the right one. A model chooses the candidate whose
continuation it finds likeliest after its context: by the whole continuation's nats (`raw`) or
by nats a byte of it (`norm`), the rule each task is usually scored by.

  pattern        recognising a pattern in what is before (made here, seeded): letter and number
                 sequences by rules, repeating motifs, induction (a list seen once, recalled
                 from its start), word-form analogies
  discrimination telling the right from the nearly right: BLiMP's 67 paradigms of grammatical
                 against ungrammatical minimal pairs (nyu-mll/blimp), and held-out corpus text
                 against near misses of it (two words swapped, a word changed, another
                 document's text)
  reasoning      ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande, SciQ, OpenBookQA
                 (zero-shot, as lm-evaluation-harness frames them); LAMBADA's last words as nats

    python -m ec.bench.tasks            # fetches the public sets into data/bench and writes items
"""
import json
import random
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data" / "bench"

SOURCES = {
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet"),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet"),
    "piqa": ("baber/piqa", "piqa_validation.parquet"),
    "hellaswag": ("Rowan/hellaswag", "data/validation-00000-of-00001.parquet"),
    "winogrande": ("allenai/winogrande", "winogrande_xl/validation-00000-of-00001.parquet"),
    "sciq": ("allenai/sciq", "data/test-00000-of-00001.parquet"),
    "openbookqa": ("allenai/openbookqa", "main/test-00000-of-00001.parquet"),
    "lambada": ("EleutherAI/lambada_openai", "data/lambada_test_en.jsonl"),
}

GROUPS = {
    "pattern": ["pattern_letters", "pattern_numbers", "pattern_motifs", "pattern_induction", "pattern_analogy"],
    "discrimination": ["blimp", "corpus_near_miss"],
    "reasoning": ["arc_easy", "arc_challenge", "piqa", "hellaswag", "winogrande", "sciq", "openbookqa"],
}


def fetch(repo, path):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, path, repo_type="dataset", local_dir=BENCH / "raw" / repo.replace("/", "__"))


def frame(table):
    import pandas as pd
    if str(table).endswith(".jsonl"):
        return pd.read_json(table, lines=True)
    return pd.read_parquet(table)


def item(task, i, pairs, label, rule):
    return {"task": task, "id": i, "candidates": [list(p) for p in pairs], "label": int(label), "rule": rule}


# --- reasoning (lm-evaluation-harness's framings) ---

def hellaswag_clean(text):
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def reasoning_items():
    out = []
    df = frame(fetch(*SOURCES["arc_easy"]))
    for task in ("arc_easy", "arc_challenge"):
        df = frame(fetch(*SOURCES[task]))
        for i, r in df.iterrows():
            labels = list(r.choices["label"])
            if r.answerKey not in labels:
                continue
            ctx = f"Question: {r.question}\nAnswer:"
            out.append(item(task, i, [(ctx, " " + t) for t in r.choices["text"]], labels.index(r.answerKey), "norm"))
    df = frame(fetch(*SOURCES["piqa"]))
    for i, r in df.iterrows():
        ctx = f"Question: {r.goal}\nAnswer:"
        out.append(item("piqa", i, [(ctx, " " + r.sol1), (ctx, " " + r.sol2)], int(r.label), "norm"))
    df = frame(fetch(*SOURCES["hellaswag"]))
    for i, r in df.iterrows():
        ctx = hellaswag_clean(r.activity_label + ": " + r.ctx_a + " " + r.ctx_b.capitalize())
        out.append(item("hellaswag", i, [(ctx, " " + hellaswag_clean(e)) for e in r.endings], int(r.label), "norm"))
    df = frame(fetch(*SOURCES["winogrande"]))
    for i, r in df.iterrows():
        at = r.sentence.index("_")
        suffix = " " + r.sentence[at + 1:].strip()
        pairs = [(r.sentence[:at] + opt, suffix) for opt in (r.option1, r.option2)]
        out.append(item("winogrande", i, pairs, int(r.answer) - 1, "raw"))
    df = frame(fetch(*SOURCES["sciq"]))
    for i, r in df.iterrows():
        ctx = f"{r.support.strip()}\nQuestion: {r.question}\nAnswer:".lstrip()
        options = [r.distractor1, r.distractor2, r.distractor3, r.correct_answer]
        out.append(item("sciq", i, [(ctx, " " + o) for o in options], 3, "raw"))
    df = frame(fetch(*SOURCES["openbookqa"]))
    for i, r in df.iterrows():
        labels = list(r.choices["label"])
        out.append(item("openbookqa", i, [(r.question_stem, " " + t) for t in r.choices["text"]], labels.index(r.answerKey), "norm"))
    return out


def lambada_items():
    df = frame(fetch(*SOURCES["lambada"]))
    out = []
    for i, r in df.iterrows():
        text = r.text
        at = text.rstrip().rfind(" ")
        out.append({"task": "lambada", "id": i, "context": text[:at], "word": text[at:]})
    return out


# --- discrimination ---

def blimp_items(per_paradigm=1000):
    from huggingface_hub import list_repo_files
    out = []
    files = [f for f in list_repo_files("nyu-mll/blimp", repo_type="dataset") if f.endswith(".parquet")]
    for f in sorted(files):
        paradigm = f.split("/")[0]
        df = frame(fetch("nyu-mll/blimp", f)).head(per_paradigm)
        for i, r in df.iterrows():
            out.append(item("blimp", f"{paradigm}/{i}", [("", r.sentence_good), ("", r.sentence_bad)], 0, "raw") | {"paradigm": paradigm})
    return out


def corpus_near_miss_items(count=1000, seed=3):
    """Held-out corpus text: a context of the start of a document, its true next words, and
    three near misses: two neighbouring words swapped, one word changed for a word from
    elsewhere in the held-out text, the same span of another document."""
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from ec import data
    tok = data.load_tokenizer()
    val = data.stream("val")
    end = data.meta()["end"]
    ends = np.nonzero(np.asarray(val) == end)[0]
    starts = np.concatenate([[0], ends[:-1] + 1])
    rng = random.Random(seed)
    docs = []
    for s, e in zip(starts, ends):
        if e - s > 400:
            docs.append((int(s), int(e)))
    rng.shuffle(docs)
    words_pool = []
    for s, e in docs[:200]:
        words_pool += tok.decode(list(map(int, val[s:s + 300]))).split()
    words_pool = [w for w in words_pool if w.isalpha() and len(w) > 2]
    out = []
    for k, (s, e) in enumerate(docs[200:200 + count]):
        text = tok.decode(list(map(int, val[s:s + 400])))
        words = text.split(" ")
        if len(words) < 60:
            continue
        cut = len(words) - 25
        ctx, cont = " ".join(words[:cut]), words[cut:cut + 14]
        true = " " + " ".join(cont)
        swapped = list(cont)
        j = rng.randrange(0, len(swapped) - 1)
        while swapped[j] == swapped[j + 1]:
            j = rng.randrange(0, len(swapped) - 1)
        swapped[j], swapped[j + 1] = swapped[j + 1], swapped[j]
        changed = list(cont)
        j = rng.randrange(0, len(changed))
        new = rng.choice(words_pool)
        while new == changed[j]:
            new = rng.choice(words_pool)
        changed[j] = new
        os_, oe = docs[rng.randrange(0, 200)]
        other = tok.decode(list(map(int, val[os_ + 120:os_ + 160]))).split(" ")[1:15]
        cands = [true, " " + " ".join(swapped), " " + " ".join(changed), " " + " ".join(other)]
        order = list(range(4))
        rng.shuffle(order)
        out.append(item("corpus_near_miss", k, [(ctx, cands[o]) for o in order], order.index(0), "raw"))
    return out


# --- pattern recognition (made here) ---

LETTERS = string.ascii_uppercase
WORDS = ("red blue green black white apple river stone cloud house horse bread chair light music paper glass storm bird "
         "garden window silver winter summer forest candle island mirror ocean pencil rocket violin zebra tiger lemon").split()
ANALOGIES = [("cat", "cats"), ("dog", "dogs"), ("box", "boxes"), ("child", "children"), ("mouse", "mice"), ("tree", "trees"),
             ("walk", "walked"), ("jump", "jumped"), ("play", "played"), ("run", "ran"), ("eat", "ate"), ("see", "saw"),
             ("big", "bigger"), ("small", "smaller"), ("fast", "faster"), ("happy", "happier"), ("good", "better"), ("bad", "worse"),
             ("man", "woman"), ("king", "queen"), ("boy", "girl"), ("father", "mother"), ("brother", "sister"), ("uncle", "aunt"),
             ("hot", "cold"), ("up", "down"), ("day", "night"), ("open", "close"), ("early", "late"), ("full", "empty"),
             ("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Egypt", "Cairo"), ("Germany", "Berlin")]
ANALOGY_KINDS = [ANALOGIES[0:6], ANALOGIES[6:12], ANALOGIES[12:18], ANALOGIES[18:24], ANALOGIES[24:30], ANALOGIES[30:36]]


def _options(rng, right, wrongs):
    wrongs = [w for w in dict.fromkeys(wrongs) if w != right][:3]
    opts = [right] + wrongs
    order = list(range(len(opts)))
    rng.shuffle(order)
    return [opts[o] for o in order], order.index(0)


def pattern_items(per_kind=250, seed=11):
    rng = random.Random(seed)
    out = []
    # letters by rules
    for i in range(per_kind):
        rule = rng.choice(["period", "skip", "double", "back"])
        if rule == "period":
            period = rng.randint(2, 4)
            motif = rng.sample(LETTERS, period)
            seq = [motif[j % period] for j in range(rng.randint(2 * period + 1, 3 * period + 2))]
            right = motif[len(seq) % period]
        elif rule == "skip":
            step = rng.randint(1, 3)
            start = rng.randint(0, 25 - 7 * step)
            seq = [LETTERS[start + step * j] for j in range(rng.randint(4, 6))]
            right = LETTERS[start + step * len(seq)]
        elif rule == "double":
            start = rng.randint(0, 20)
            n = rng.randint(5, 9)
            seq = [LETTERS[start + j // 2] for j in range(n)]
            right = LETTERS[start + n // 2]
        else:
            start = rng.randint(8, 25)
            step = rng.randint(1, 2)
            seq = [LETTERS[start - step * j] for j in range(rng.randint(4, 6))]
            right = LETTERS[start - step * len(seq)]
        wrong = rng.sample([c for c in LETTERS if c != right and c not in seq[-1:]], 3)
        opts, label = _options(rng, right, wrong)
        out.append(item("pattern_letters", i, [("Sequence: " + " ".join(seq), " " + o) for o in opts], label, "raw"))
    # numbers by rules
    for i in range(per_kind):
        rule = rng.choice(["add", "mul", "alternate", "square", "sum"])
        if rule == "add":
            a, d = rng.randint(1, 40), rng.randint(2, 12)
            seq = [a + d * j for j in range(rng.randint(4, 6))]
            right = seq[-1] + d
        elif rule == "mul":
            a, m = rng.randint(1, 5), rng.choice([2, 3])
            seq = [a * m ** j for j in range(rng.randint(4, 5))]
            right = seq[-1] * m
        elif rule == "alternate":
            x, y = rng.sample(range(1, 50), 2)
            seq = [x if j % 2 == 0 else y for j in range(rng.randint(5, 7))]
            right = x if len(seq) % 2 == 0 else y
        elif rule == "square":
            s0 = rng.randint(1, 6)
            seq = [(s0 + j) ** 2 for j in range(4)]
            right = (s0 + 4) ** 2
        else:
            a, b = rng.randint(1, 5), rng.randint(1, 5)
            seq = [a, b]
            while len(seq) < 6:
                seq.append(seq[-1] + seq[-2])
            right = seq[-1] + seq[-2]
        wrong = [right + d for d in rng.sample([-3, -2, -1, 1, 2, 3, 5, 10], 3)]
        opts, label = _options(rng, str(right), [str(w) for w in wrong])
        out.append(item("pattern_numbers", i, [("Sequence: " + ", ".join(map(str, seq)) + ",", " " + o) for o in opts], label, "raw"))
    # repeating motifs of words
    for i in range(per_kind):
        period = rng.randint(2, 3)
        motif = rng.sample(WORDS, period)
        n = rng.randint(2 * period + 1, 3 * period + 1)
        seq = [motif[j % period] for j in range(n)]
        right = motif[n % period]
        wrong = rng.sample([w for w in WORDS if w not in motif], 2) + [m for m in motif if m != right][:1]
        opts, label = _options(rng, right, wrong)
        out.append(item("pattern_motifs", i, [(" ".join(seq), " " + o) for o in opts], label, "raw"))
    # induction: a list seen once, its start seen again
    for i in range(per_kind):
        lst = rng.sample(WORDS, 8)
        cut = rng.randint(2, 6)
        ctx = "List: " + " ".join(lst) + ". Again: " + " ".join(lst[:cut])
        right = lst[cut]
        wrong = rng.sample([w for j, w in enumerate(lst) if j != cut], 3)
        opts, label = _options(rng, right, wrong)
        out.append(item("pattern_induction", i, [(ctx, " " + o) for o in opts], label, "raw"))
    # analogies: two examples of a relation, then a third
    for i in range(per_kind):
        kind = rng.choice(ANALOGY_KINDS)
        (a1, b1), (a2, b2), (q, right) = rng.sample(kind, 3)
        ctx = f"{a1} is to {b1} as {a2} is to {b2}, and {q} is to"
        others = [b for k in ANALOGY_KINDS if k is not kind for _, b in k]
        wrong = [q] + rng.sample(others, 2)
        opts, label = _options(rng, right, wrong)
        out.append(item("pattern_analogy", i, [(ctx, " " + o) for o in opts], label, "raw"))
    return out


def write_all():
    BENCH.mkdir(parents=True, exist_ok=True)
    sets = {"pattern": pattern_items(), "blimp": blimp_items(), "corpus_near_miss": corpus_near_miss_items(),
            "reasoning": reasoning_items(), "lambada": lambada_items()}
    for name, items in sets.items():
        with open(BENCH / f"{name}.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
        tasks = {}
        for it in items:
            tasks[it["task"]] = tasks.get(it["task"], 0) + 1
        print(name, tasks)


def load(name):
    with open(BENCH / f"{name}.jsonl") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    write_all()
