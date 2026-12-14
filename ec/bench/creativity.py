"""Creativity: what a model writes when it goes on from the opening of a held-out document,
judged for novelty and for soundness.

  prompts      the first two thoughts (48 pieces) of 150 held-out documents; each model writes
               the next two thoughts (48 pieces), 8 times for each prompt
  sound        a judge model none of the contestants is (Qwen3.5-2B-Base) reads the prompt and the
               continuation; a continuation is sound when the judge finds it no more than 30 %
               less likely a byte than the document's own continuation
  novel        the share of its word 4-grams found neither in its prompt nor anywhere in 40 M
               pieces of the training corpus
  diverse      distinct word 2- and 3-grams among a prompt's 8 continuations
  creative     novel and sound together: the mean over continuations of novelty x soundness
"""
import hashlib
import json
import re

import numpy as np
import torch

from .. import data
from ..codec import LENGTH

JUDGE = "Qwen/Qwen3.5-2B-Base"


def words(text):
    return re.findall(r"[A-Za-z0-9']+", text.lower())


def grams(ws, n):
    return [" ".join(ws[i:i + n]) for i in range(len(ws) - n + 1)]


def hash64(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def training_index(path, pieces=40_000_000, chunk=2_000_000):
    """Sorted hashes of the word 4-grams of the first `pieces` of the training stream (streamed)."""
    if path.exists():
        return np.load(path)
    tok = data.load_tokenizer()
    stream = data.stream("train")
    found = []
    for at in range(0, pieces, chunk):
        text = tok.decode(list(map(int, stream[at:at + chunk])))
        ws = words(text)
        found.append(np.unique(np.fromiter((hash64(g) for g in grams(ws, 4)), dtype=np.uint64)))
    index = np.unique(np.concatenate(found))
    np.save(path, index)
    return index


def prompts(count=150, seed=9):
    """(prompt pieces [48], the document's own next 48 pieces) from held-out documents."""
    val = data.aligned("val")
    end = data.meta()["end"]
    th = np.asarray(val[: len(val) // LENGTH * LENGTH]).reshape(-1, LENGTH)
    has_end = (th == end).any(1)
    starts = np.concatenate([[0], np.nonzero(has_end[:-1])[0] + 1])
    rng = np.random.default_rng(seed)
    out = []
    for i in rng.permutation(len(starts)):
        at = starts[i] * LENGTH
        piece = np.asarray(val[at:at + 4 * LENGTH]).astype(np.int64)
        if (piece == end).any():
            continue
        out.append((piece[:2 * LENGTH], piece[2 * LENGTH:]))
        if len(out) == count:
            break
    return out


class Judge:
    def __init__(self, device="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(JUDGE)
        self.model = AutoModelForCausalLM.from_pretrained(JUDGE, dtype=torch.bfloat16).to(device).eval()
        self.device = device

    @torch.no_grad()
    def nats_per_byte(self, prompt, conts, batch=16):
        out = []
        p = self.tok(prompt, add_special_tokens=False).input_ids
        for i in range(0, len(conts), batch):
            rows = [p + self.tok(c, add_special_tokens=False).input_ids for c in conts[i:i + batch]]
            n = max(len(r) for r in rows)
            ids = torch.full((len(rows), n), self.tok.pad_token_id or 0, dtype=torch.long)
            mask = torch.zeros(len(rows), n, dtype=torch.long)
            for r, row in enumerate(rows):
                ids[r, :len(row)] = torch.tensor(row)
                mask[r, :len(row)] = 1
            logits = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).logits.float()
            nll = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].to(self.device).reshape(-1), reduction="none").view(len(rows), -1)
            for r, row in enumerate(rows):
                c = conts[i + r]
                nb = max(len(c.encode("utf-8")), 1)
                out.append(float(nll[r, len(p) - 1:len(row) - 1].sum()) / nb)
        return out


def measure(samples, index, judge_scores=None):
    """samples: [{prompt, reference, conts: [text]}] (with judge scores filled in) -> the metrics."""
    novel, sound, creative, d2, d3, judged, ref_judged = [], [], [], [], [], [], []
    for s in samples:
        pw = set(grams(words(s["prompt"]), 4))
        per = []
        for c, j in zip(s["conts"], s["judge"]):
            g = grams(words(c), 4)
            if g:
                h = np.fromiter((hash64(x) for x in g), dtype=np.uint64)
                seen = np.isin(h, index) | np.array([x in pw for x in g])
                nov = float(1.0 - seen.mean())
            else:
                nov = 0.0
            ok = float(j <= 1.3 * s["reference_judge"]) if c.strip() else 0.0
            novel.append(nov)
            sound.append(ok)
            creative.append(nov * ok)
            judged.append(j)
        all_w = [words(c) for c in s["conts"]]
        g2 = [x for w in all_w for x in grams(w, 2)]
        g3 = [x for w in all_w for x in grams(w, 3)]
        d2.append(len(set(g2)) / max(len(g2), 1))
        d3.append(len(set(g3)) / max(len(g3), 1))
        ref_judged.append(s["reference_judge"])
    return {"novelty": float(np.mean(novel)), "sound": float(np.mean(sound)), "creative": float(np.mean(creative)),
            "distinct2": float(np.mean(d2)), "distinct3": float(np.mean(d3)), "judge_nats_per_byte": float(np.mean(judged)),
            "reference_judge_nats_per_byte": float(np.mean(ref_judged))}
