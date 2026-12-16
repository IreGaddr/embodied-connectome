"""How each model is scored: the same quantity for all of them.

A candidate continuation c after a context x is scored by the nats of c and then the end of the
text, beyond the nats of the text ending right after x:

    S(c | x) = -log p(c, END | x) + log p(END | x)

Every model reads the same thing: the end piece before the context (the context starts a
document, as after another's end), then the context, then the candidate, then the end. For the
Embodied Connectome, which thinks a thought of 24 pieces at a time, the text is laid out as the
corpus is (the first thought the end piece filled out, the document starting a thought, its
last thought filled out after its end), and p is the code length of each thought after the
first: its seven levels of codes and its pieces, given the thoughts before (at most 16, as it
was taught). For the transformer and the open models p is the product of the next pieces'
probabilities, with the same context reach for ours (windows of 17 thoughts: each piece scored
in a window whose first thought it is not in).

Byte counts are of the text's UTF-8; the end piece has none.
"""
import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from .. import data
from ..codec import LENGTH, LEVELS
from ..mind import PIECES

THOUGHTS = 17


class OurTokens:
    def __init__(self):
        self.tok = data.load_tokenizer()
        self.end = data.meta()["end"]
        self._bytes = np.array([len(self.tok.id_to_token(i)) for i in range(self.tok.get_vocab_size())])
        self._bytes[self.end] = 0

    def encode(self, text):
        return self.tok.encode(text).ids if text else []

    def bytes_of(self, ids):
        return int(self._bytes[np.asarray(ids, dtype=np.int64)].sum()) if len(ids) else 0

    def decode(self, ids):
        return self.tok.decode(list(map(int, ids)))

    def laid_out(self, ids):
        """END x 24, the text, END, filled to a thought: [n*24]."""
        seq = [self.end] * LENGTH + list(ids) + [self.end]
        seq += [self.end] * ((-len(seq)) % LENGTH)
        return seq


# --- the Embodied Connectome ---

class MindScorer:
    """Code lengths of laid-out texts, a thought at a time, batched by length."""

    def __init__(self, mind, teacher, tokens: OurTokens, language=1.0, held=1.0, batch_thoughts=96):
        self.mind, self.teacher, self.t = mind.eval(), teacher, tokens
        self.language, self.held = language, held
        self.batch_thoughts = batch_thoughts

    @torch.no_grad()
    def thought_costs(self, seqs):
        """For each laid-out sequence (lists of pieces, n*24), the nats of every thought after the
        first [n-1] and its valence [n-1]."""
        results = [None] * len(seqs)
        windows = []           # (seq index, first thought, window pieces)
        for i, s in enumerate(seqs):
            n = len(s) // LENGTH
            start = 0
            while start < n - 1:
                stop = min(n, start + THOUGHTS)
                windows.append((i, start, s[start * LENGTH:stop * LENGTH]))
                start += THOUGHTS - 1
        by_len = defaultdict(list)
        for w in windows:
            by_len[len(w[2]) // LENGTH].append(w)
        costs = {i: np.zeros(len(s) // LENGTH - 1) for i, s in enumerate(seqs)}
        vals = {i: np.zeros(len(s) // LENGTH - 1) for i, s in enumerate(seqs)}
        neg, corrupt = self.teacher.negatives, self.teacher.corrupt
        self.teacher.negatives, self.teacher.corrupt = 0, 0.0
        thoughts_saved = self.teacher.thoughts
        try:
            for n, ws in by_len.items():
                per = max(1, self.batch_thoughts // n)
                self.teacher.thoughts = n
                for k in range(0, len(ws), per):
                    chunk = ws[k:k + per]
                    tokens = torch.tensor([w[2] for w in chunk], dtype=torch.long)
                    lesson = self.teacher.lesson(tokens)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        outs, valence = self.mind(lesson["memory"], lesson["heard"], lesson["so_far"], lesson["when"],
                                                  language=self.language, held=self.held, spoken=lesson["spoken"], memory_pieces=lesson["memory_pieces"])
                    total = 0.0
                    # (a speaking mind's text costs its pieces alone; the codes are its thinking)
                    first = PIECES if self.mind.config.spoken else 0
                    for level, (o, tgt) in enumerate(zip(outs, lesson["targets"])):
                        if level < first:
                            continue
                        ce = F.cross_entropy(o.float().reshape(-1, o.shape[-1]), tgt.reshape(-1), reduction="none").view(tgt.shape)
                        if level == PIECES:
                            ce = ce.masked_fill(lesson["fill"], 0.0)
                        total = total + ce.sum(-1)
                    total = total.cpu().numpy()
                    valence = valence.float().cpu().numpy()
                    for j, (i, start, _) in enumerate(chunk):
                        costs[i][start:start + n - 1] = total[j]
                        vals[i][start:start + n - 1] = valence[j]
        finally:
            self.teacher.thoughts, self.teacher.negatives, self.teacher.corrupt = thoughts_saved, neg, corrupt
        return [costs[i] for i in range(len(seqs))], [vals[i] for i in range(len(seqs))]

    def candidates(self, pairs):
        """pairs [(context text, continuation text)] -> S (nats), continuation bytes, valence
        (the mean over the thoughts the continuation is in)."""
        ctx_ids = {}
        for x, _ in pairs:
            if x not in ctx_ids:
                ctx_ids[x] = self.t.encode(x)
        full = []
        for x, c in pairs:
            ids = ctx_ids[x] + self.t.encode(c)
            full.append((x, ids))
        ctx_list = list(ctx_ids)
        seqs = [self.t.laid_out(ctx_ids[x]) for x in ctx_list] + [self.t.laid_out(ids) for _, ids in full]
        costs, vals = self.thought_costs(seqs)
        ctx_cost = {x: costs[k].sum() for k, x in enumerate(ctx_list)}
        out = []
        for j, ((x, c), (_, ids)) in enumerate(zip(pairs, full)):
            k = len(ctx_list) + j
            first = (LENGTH + len(ctx_ids[x])) // LENGTH - 1          # the first scored thought with a piece of c
            v = vals[k][first:].mean() if len(vals[k][first:]) else 0.0
            out.append((costs[k].sum() - ctx_cost[x], self.t.bytes_of(ids[len(ctx_ids[x]):]), float(v)))
        return out

    def stream_bits(self, windows):
        """Nats and bytes over held-out windows of 17 thoughts (thoughts 1..16 scored)."""
        seqs = [list(map(int, w)) for w in windows]
        costs, _ = self.thought_costs(seqs)
        nats = sum(c.sum() for c in costs)
        nbytes = sum(self.t.bytes_of([p for p, f in zip(w[LENGTH:], data.fill_mask(torch.tensor(w))[LENGTH:].tolist()) if not f]) for w in seqs)
        return nats, nbytes


# --- token models: ours (transformer) and open ones ---

class TokenScorer:
    """Any next-piece model: logits(ids [B, T]) -> [B, T, vocab]."""

    def __init__(self, logits_fn, encode, end, bytes_of, window=None, bos_layout=True, batch_tokens=16384):
        self.logits_fn, self.encode, self.end, self.bytes_of = logits_fn, encode, end, bytes_of
        self.window = window
        self.bos_layout = bos_layout
        self.batch_tokens = batch_tokens

    @torch.no_grad()
    def piece_nats(self, seqs, score_from):
        """For each sequence of ids, -log p of each piece from index score_from[i] on, given
        what is before it (within windows of `window` pieces for ours: each scored piece in the
        window of 17 thoughts whose first thought it is not in)."""
        jobs = []          # (seq, window start, window ids)
        for i, s in enumerate(seqs):
            if self.window is None or len(s) <= self.window:
                jobs.append((i, 0, s))
            else:
                start = 0
                while start + LENGTH < len(s):
                    jobs.append((i, start, s[start:start + self.window]))
                    start += self.window - LENGTH
        out = [np.full(len(s), np.nan) for s in seqs]
        jobs.sort(key=lambda j: len(j[2]))
        k = 0
        while k < len(jobs):
            # (jobs are sorted shortest first: take as many as fit the budget at the length of
            # the longest one taken)
            n = 1
            while k + n < len(jobs) and (n + 1) * len(jobs[k + n][2]) <= self.batch_tokens:
                n += 1
            chunk = jobs[k:k + n]
            longest = max(len(j[2]) for j in chunk)
            ids = torch.full((len(chunk), longest), self.end, dtype=torch.long)
            for r, (_, _, w) in enumerate(chunk):
                ids[r, :len(w)] = torch.tensor(w)
            ids = ids.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.logits_fn(ids[:, :-1])
            nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none").view(len(chunk), -1).cpu().numpy()
            for r, (i, start, w) in enumerate(chunk):
                first = LENGTH if start > 0 else 1
                for p in range(first, len(w)):
                    if np.isnan(out[i][start + p]):
                        out[i][start + p] = nll[r, p - 1]
            k += len(chunk)
        return out

    def candidates(self, pairs):
        seqs, bounds = [], []
        for x, c in pairs:
            xi, ci = self.encode(x), self.encode(c)
            head = [self.end] * (LENGTH if self.bos_layout else 1)
            seqs.append(head + xi + ci + [self.end])
            bounds.append((len(head) + len(xi), len(ci)))
        # p(END | x): from the sequence with x alone
        ends = {}
        ctx_seqs = []
        for x, _ in pairs:
            if x not in ends:
                ends[x] = len(ctx_seqs)
                head = [self.end] * (LENGTH if self.bos_layout else 1)
                ctx_seqs.append(head + self.encode(x) + [self.end])
        nll = self.piece_nats(seqs + ctx_seqs, None)
        out = []
        for j, ((x, c), (b, n)) in enumerate(zip(pairs, bounds)):
            cont = nll[j][b:b + n + 1].sum()
            alone = nll[len(seqs) + ends[x]][-1]
            out.append((cont - alone, self.bytes_of(seqs[j][b:b + n]), 0.0))
        return out


def accuracy(items, scored, rule=None):
    """items, scored [(S, bytes, valence)] per candidate in order -> share right."""
    right, at = 0, 0
    for it in items:
        k = len(it["candidates"])
        s = scored[at:at + k]
        at += k
        r = rule or it["rule"]
        key = [v[0] / max(v[1], 1) if r == "norm" else v[0] for v in s]
        right += int(np.argmin(key) == it["label"])
    return right / max(len(items), 1)
