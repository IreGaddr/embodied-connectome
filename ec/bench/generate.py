"""Continuing a text: the Embodied Connectome imagining thought by thought (with and without
creativity and rationale), token models sampling piece by piece (with and without choosing the
best of as many tries by their own likelihood: the fair match for rationale's choice)."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from ..codec import LENGTH, LEVELS, THOUGHT_LEVELS, stretch
from ..mind import PIECES


def sample(logits, temperature, generator):
    if temperature <= 0:
        return logits.argmax(-1)
    p = torch.softmax(logits.float() / temperature, -1)
    flat = p.reshape(-1, p.shape[-1])
    return torch.multinomial(flat, 1, generator=generator).view(p.shape[:-1])


class Imagining:
    """The Embodied Connectome continuing a text a thought at a time."""

    def __init__(self, mind, codec, end, language=1.0, held=1.0, device="cuda"):
        self.mind, self.codec, self.end, self.device = mind.eval(), codec, end, device
        self.language, self.held = language, held

    @torch.no_grad()
    def thought(self, memory, heard, k, temperature=1.0, loosen=0.0, generator=None, pieces=None):
        """k candidate next thoughts. memory [1, M, 24, latent]; heard [1, 24]. -> pieces
        [k, 24], codes (list of 7 [k, n]), valence [k], the nats the mind gave its own choices [k]."""
        kept = [r.expand(k, -1, -1) for r in self.mind.remember(memory, self.language, self.held, pieces)]
        heard = heard.expand(k, -1)
        ids, total = [], None
        own = torch.zeros(k, device=self.device)
        for level in range(len(THOUGHT_LEVELS)):
            if level == PIECES and self.mind.config.spoken:
                return self._speak(kept, heard, ids, k, temperature, loosen, generator)
            so_far = torch.zeros(k, LENGTH, self.codec.latent, device=self.device) if total is None else total
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs, valence = self.mind.think(kept, heard, [so_far], [level], self.language, self.held, loosen=loosen, generator=generator)
            logits = outs[0].float()
            if level < PIECES:
                code = sample(logits, temperature, generator)
                own += -torch.log_softmax(logits, -1).gather(-1, code[..., None]).squeeze(-1).sum(-1)
                ids.append(code)
                up = stretch(self.codec.book[level][code], LENGTH)
                total = up if total is None else total + up
            else:
                pieces = logits.argmax(-1)
                own += -torch.log_softmax(logits, -1).gather(-1, pieces[..., None]).squeeze(-1).sum(-1)
                return pieces, ids, valence.float(), own

    @torch.no_grad()
    def _speak(self, kept, heard, ids, k, temperature, loosen, generator):
        """The thought's pieces spoken one by one (each from those before it), the END piece
        filling out the rest once said; then the valence of the whole thought, its codes and its
        pieces. -> pieces, codes, valence, the nats of the pieces it chose."""
        pieces = torch.full((k, LENGTH), self.end, dtype=torch.long, device=self.device)
        done = torch.zeros(k, dtype=torch.bool, device=self.device)
        own = torch.zeros(k, device=self.device)
        for j in range(LENGTH):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs, _ = self.mind.think(kept, heard, [None], [PIECES], self.language, self.held, loosen=loosen, generator=generator, spoken=pieces)
            logits = outs[0][:, j].float()
            piece = sample(logits, temperature, generator)
            piece = torch.where(done, torch.full_like(piece, self.end), piece)
            own += torch.where(done, torch.zeros_like(own), -torch.log_softmax(logits, -1).gather(-1, piece[:, None]).squeeze(-1))
            pieces[:, j] = piece
            done |= piece == self.end
            if bool(done.all()):
                break
        # the whole thought at once, for its valence
        running = self.codec.running(ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, valence = self.mind.think(kept, heard, [r.float() for r in running], list(range(len(THOUGHT_LEVELS))), self.language, self.held, spoken=pieces)
        return pieces, ids, valence.float(), own

    @torch.no_grad()
    def continue_text(self, context_thoughts, thoughts, mode="plain", temperature=1.0, creativity=0.5, rationale=5, seed=0):
        """context_thoughts [n, 24] laid-out pieces (the first is the end piece filled out);
        `thoughts` more are imagined. mode: plain (one sampled thought each time), creative
        (rationale weighs `rationale` candidates, one conventional and the rest imagined with
        APL loosened by `creativity`; a breach is taken only when its valence beats the
        conventional one's by a margin that shrinks as creativity grows). -> pieces, and how
        many breaches were taken."""
        g = torch.Generator(device=self.device).manual_seed(seed)
        seq = context_thoughts.to(self.device)
        breaches = 0
        for _ in range(thoughts):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, total = self.codec.codes_of(seq[-16:])
            memory = total.float()[None]
            remembered = seq[-16:][None]
            heard = seq[-1:]
            if mode == "plain":
                pieces, _, _, _ = self.thought(memory, heard, 1, temperature, 0.0, g, remembered)
                chosen = pieces[0]
            else:
                plain, _, v_plain, own_plain = self.thought(memory, heard, 1, temperature, 0.0, g, remembered)
                bold, _, v_bold, own_bold = self.thought(memory, heard, max(1, rationale - 1), temperature, 2.0 * creativity, g, remembered)
                best = int(v_bold.argmax())
                margin = 2.0 * (1.0 - creativity)
                if float(v_bold[best]) > float(v_plain[0]) + margin:
                    chosen = bold[best]
                    breaches += 1
                else:
                    chosen = plain[0]
            seq = torch.cat([seq, chosen[None]], 0)
            if (chosen == self.end).any():
                break
        return seq[len(context_thoughts):].reshape(-1), breaches


class Sampling:
    """A next-piece model continuing a text piece by piece."""

    def __init__(self, logits_fn, end, device="cuda"):
        self.logits_fn, self.end, self.device = logits_fn, end, device

    @torch.no_grad()
    def continue_text(self, context, pieces, k=1, temperature=1.0, seed=0):
        """context [T] ids -> k continuations [k, pieces] and each one's own nats."""
        g = torch.Generator(device=self.device).manual_seed(seed)
        ids = context.to(self.device)[None].expand(k, -1).clone()
        own = torch.zeros(k, device=self.device)
        done = torch.zeros(k, dtype=torch.bool, device=self.device)
        for _ in range(pieces):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.logits_fn(ids)[:, -1].float()
            nxt = sample(logits, temperature, g)
            own += torch.where(done, 0.0, -torch.log_softmax(logits, -1).gather(-1, nxt[:, None]).squeeze(-1))
            nxt = torch.where(done, torch.full_like(nxt, self.end), nxt)
            done |= nxt == self.end
            ids = torch.cat([ids, nxt[:, None]], 1)
        return ids[:, context.shape[0]:], own
