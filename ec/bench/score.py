"""Unified benchmark scoring for Embodied Connectome, local Transformer, and open LLMs.

Every model is scored on the exact same quantity:
    S(c | x) = -log p(c, END | x) + log p(END | x)
over identical 17-thought (408-piece) sliding windows, with zero information leakage.
For the Embodied Connectome, `MindScorer` ALSO evaluates Mushroom Body MBON valence on
continuation thoughts for rationale-augmented scoring.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .. import data
from ..codec import LENGTH

THOUGHTS = 17
WINDOW = THOUGHTS * LENGTH    # 408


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
        seq = [self.end] * LENGTH + list(ids) + [self.end]
        seq += [self.end] * ((-len(seq)) % LENGTH)
        return seq


# --- the Embodied Connectome ---

class MindScorer:
    """Fast, OOM-free exact token likelihood + Mushroom Body valence scorer for ConnectomeMind."""

    def __init__(self, mind, teacher, tokens: OurTokens, language=1.0, held=1.0, batch_tokens=3264):
        self.mind, self.teacher, self.t = mind.eval(), teacher, tokens
        self.codec = teacher.codec
        self.language, self.held = language, held
        self.batch_tokens = batch_tokens    # 8 x 408 = 3,264 tokens (fits easily in 12 GB VRAM)

    @torch.no_grad()
    def piece_nats(self, seqs):
        """For each sequence of token ids, exact -log p of every token given prior tokens
        (in 408-token windows, matching `TokenScorer` identically)."""
        jobs = []
        for i, s in enumerate(seqs):
            if len(s) <= WINDOW:
                jobs.append((i, 0, s))
            else:
                start = 0
                while start + LENGTH < len(s):
                    jobs.append((i, start, s[start:start + WINDOW]))
                    start += WINDOW - LENGTH
        out = [np.full(len(s), np.nan) for s in seqs]
        jobs.sort(key=lambda j: len(j[2]))
        k = 0
        while k < len(jobs):
            n = 1
            while k + n < len(jobs) and (n + 1) * len(jobs[k + n][2]) <= self.batch_tokens:
                n += 1
            chunk = jobs[k:k + n]
            longest = max(len(j[2]) for j in chunk)
            ids = torch.full((len(chunk), longest), self.t.end, dtype=torch.long)
            for r, (_, _, w) in enumerate(chunk):
                ids[r, :len(w)] = torch.tensor(w)
            ids = ids.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.mind.forward_tokens(ids[:, :-1], language=self.language, held=self.held,
                                                  return_kvs=False, noisy=False)
            nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1),
                                  reduction="none").view(len(chunk), -1).cpu().numpy()
            for r, (i, start, w) in enumerate(chunk):
                first = LENGTH if start > 0 else 1
                for p in range(first, len(w)):
                    if np.isnan(out[i][start + p]):
                        out[i][start + p] = nll[r, p - 1]
            k += len(chunk)
        return out

    @torch.no_grad()
    def _valences(self, seqs, ctx_lens):
        """Batched MBON valence over the last thought of each sequence given its prefix."""
        vals = np.zeros(len(seqs), dtype=np.float32)
        # Group by (prefix_len, cand_len) so identical-length sequences run in batches on GPU.
        groups = {}
        for idx, s in enumerate(seqs):
            laid = s + [self.t.end] * ((-len(s)) % LENGTH)
            if len(laid) > WINDOW:
                laid = laid[-WINDOW:]
            pl = max(LENGTH, len(laid) - LENGTH)
            groups.setdefault(pl, []).append((idx, laid[:pl], laid[pl:pl + LENGTH]))
        for pl, items in groups.items():
            bsz = max(1, min(16, self.batch_tokens // (pl + LENGTH)))
            for i0 in range(0, len(items), bsz):
                chunk = items[i0:i0 + bsz]
                ctx_tok = torch.tensor([c[1] for c in chunk], dtype=torch.long, device="cuda")
                cand_tok = torch.tensor([c[2] for c in chunk], dtype=torch.long, device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, kvs = self.mind.forward_tokens(ctx_tok, language=self.language, held=self.held,
                                                      return_kvs=True, noisy=False)
                    _, cand_lat = self.codec.codes_of(cand_tok)
                    v = self.mind.judge_candidates(kvs, pl, cand_tok, cand_lat.float(),
                                                   language=self.language, held=self.held, noisy=False)
                for (orig_idx, _, _), val in zip(chunk, v.float().cpu().tolist()):
                    vals[orig_idx] = val
        return vals

    def candidates(self, pairs, with_valence=True):
        """pairs [(context text, continuation text)] -> [(S nats, continuation bytes, valence)]."""
        seqs, bounds, ctx_lens = [], [], []
        for x, c in pairs:
            xi, ci = self.t.encode(x), self.t.encode(c)
            head = [self.t.end] * LENGTH
            seqs.append(head + xi + ci + [self.t.end])
            bounds.append((len(head) + len(xi), len(ci)))
            ctx_lens.append(len(head) + len(xi))
        ends = {}
        ctx_seqs = []
        for x, _ in pairs:
            if x not in ends:
                ends[x] = len(ctx_seqs)
                ctx_seqs.append([self.t.end] * LENGTH + self.t.encode(x) + [self.t.end])
        nll = self.piece_nats(seqs + ctx_seqs)
        vals = self._valences(seqs, ctx_lens) if with_valence and len(pairs) <= 32000 else np.zeros(len(pairs))
        out = []
        for j, ((x, c), (b, n)) in enumerate(zip(pairs, bounds)):
            cont = float(nll[j][b:b + n + 1].sum())
            alone = float(nll[len(seqs) + ends[x]][-1])
            out.append((cont - alone, self.t.bytes_of(seqs[j][b:b + n]), float(vals[j])))
        return out

    def stream_bits(self, windows):
        """Exact held-out nats and bytes over 17-thought windows (thoughts 1..16 scored)."""
        seqs = [list(map(int, w)) for w in windows]
        nll = self.piece_nats(seqs)
        nats, nbytes = 0.0, 0
        for w, n in zip(seqs, nll):
            fill = data.fill_mask(torch.tensor(w)).tolist()
            keep = [p for p in range(LENGTH, len(w)) if not fill[p]]
            nats += float(np.nansum([n[p] for p in keep]))
            nbytes += self.t.bytes_of([w[p] for p in keep])
        return nats, nbytes


# --- token models: local Transformer and open models ---

class TokenScorer:
    """Any next-piece model: logits(ids [B, T]) -> [B, T, vocab]."""

    def __init__(self, logits_fn, encode, end, bytes_of, window=None, bos_layout=True, batch_tokens=16384):
        self.logits_fn, self.encode, self.end, self.bytes_of = logits_fn, encode, end, bytes_of
        self.window = window
        self.bos_layout = bos_layout
        self.batch_tokens = batch_tokens

    @torch.no_grad()
    def piece_nats(self, seqs, score_from=None):
        jobs = []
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
            nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1),
                                  reduction="none").view(len(chunk), -1).cpu().numpy()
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
    right, at = 0, 0
    for it in items:
        k = len(it["candidates"])
        s = scored[at:at + k]
        at += k
        r = rule or it["rule"]
        key = [v[0] / max(v[1], 1) if r == "norm" else v[0] for v in s]
        right += int(np.argmin(key) == it["label"])
    return right / max(len(items), 1)
