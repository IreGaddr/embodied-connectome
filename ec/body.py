"""The body: the Embodied Connectome's eyes, body and senses, as the game's mind has them
(LostVale tools/mind/mind.py: Columns, Hop, Mind.start), on the living membrane of
ec/biophysics.py, taught from lives lived in headless Ragnavoxel (ec/lessons.py).

Layout of one beat of a life (the columns of each part of the plan):

  eye     a column for every patch of each retina (2 eyes x 12 rings x 16 sectors), as last beat
          left it and as this beat reads it: 768 columns of the eye's 628 kinds;
  body    a column for each of the body's 17 parts taking its skin's and muscles' reports, and a
          second for each that drives its muscles: 34 columns of the nerve cord's 3,713 kinds;
  brain   the memory: the two thoughts before and two recalled, each at 12 places (48 columns,
          as the text's memory columns); and one group: the ears (last beat's and this beat's),
          the nose (likewise), balance and the inner state (8 columns), the 24 word pieces heard
          and the thought's columns for each of its eight levels (1, 2, 3, 4, 6, 8, 12 codes and
          its 24 pieces) - the text's group of 84 with the senses' 8 before it. The brain's hops
          are the text's own (ConnectomeMind.hops): one brain learns from both.

Time is the heartbeat's eight slots (Heartbeat.hpp): each sense is read at its slot, a column
sees only what was read no later than itself, the thought's columns see only their own level
(thinking: every sense of the beat), and nothing looks at the body's driving columns but the
driving columns, which work at the slot being driven (lostvale Columns._make_allowed).

Between parts only the plan's own fibres carry anything: the eye's projection cells to the
brain, the cord's ascending cells to the brain, the brain's descending cells to the cord. Each
part's columns gather the other part's columns' firing by learnt heads (each with its share of
each sending kind) and what is gathered opens the plan's connections from that part to this one:
synaptic conductances on the receiving membrane, like the part's own.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import lessons as L
from .biophysics import Membrane
from .codec import LENGTH, THOUGHT_LEVELS, shrink
from .lessons import MEMORY_PLACES
from .connectome import Synapses
from .plan import BODY, BRAIN, EYE, HEARING, INNER, LIMB, MOTOR, OTHER, PART_NAMES, PROJECTION, GLAND, SIGHT, SMELL, TASTE, TOUCH, WARMTH

SENSE_COLUMNS = 8
LESSON_GROUP = SENSE_COLUMNS + LENGTH + sum(THOUGHT_LEVELS)       # 92
LESSON_THOUGHTS = L.THOUGHTS_BEFORE + L.RECALLED                    # the thoughts a beat remembers


class FreeLooking(nn.Module):
    """Columns attending to columns of a part (their own or another's), within what `allowed`
    lets each see: heads of questions (from the looking kinds' firing) and answers (from the
    looked-at kinds'); what is gathered is each head's attention over the looked-at firing of
    the sending kinds, weighted by the head's share of each."""

    def __init__(self, n_target, n_source, sources=None, heads=4, width=32):
        super().__init__()
        self.heads, self.width = heads, width
        self.ask = nn.Linear(n_target, heads * width, bias=False)
        self.answer = nn.Linear(n_source, heads * width, bias=False)
        nn.init.normal_(self.ask.weight, std=0.02)
        nn.init.normal_(self.answer.weight, std=0.02)
        if sources is not None:
            self.register_buffer("sources", torch.as_tensor(sources, dtype=torch.long))
            n_sent = len(sources)
        else:
            self.sources = None
            n_sent = n_source
        self.share = nn.Parameter(torch.full((heads, n_sent), 1.0 / heads))

    def forward(self, r_target, r_source, allowed):
        """r_target [B, Tt, Nt], r_source [B, Ts, Ns], allowed [Tt, Ts] (0 or -inf) -> [B, Tt,
        sending kinds]. A looking column with nothing it may see gathers nothing."""
        b, tt, _ = r_target.shape
        ts = r_source.shape[1]
        q = self.ask(r_target).view(b, tt, self.heads, self.width).transpose(1, 2)
        k = self.answer(r_source).view(b, ts, self.heads, self.width).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(self.width)) + allowed.to(q.dtype)
        sees = torch.isfinite(allowed).any(-1)                                     # [Tt]
        a = torch.softmax(torch.where(sees[None, None, :, None], scores, torch.zeros_like(scores)).float(), dim=-1).to(q.dtype)
        a = a * sees[None, None, :, None].to(a.dtype)
        sent = r_source if self.sources is None else r_source[..., self.sources]
        share = self.share.to(sent.dtype)
        out = None
        for h in range(self.heads):
            part = (a[:, h] @ sent) * share[h]
            out = part if out is None else out + part
        return out


class PartHop(nn.Module):
    """One step of a sensing part's columns (the eyes', the body's) on the living membrane."""

    def __init__(self, plan, part, rank, heads, field, cells):
        super().__init__()
        n = plan.size[part]
        self.part = part
        self.within = Synapses(plan, False, part, part)
        tuners = np.unique(plan.local[plan.edges(part, part, True)[0]])
        self.tuning = Synapses(plan, True, part, part) if len(tuners) else None
        self.look = FreeLooking(n, n, None, heads=heads)
        self.squeeze = nn.Linear(n, rank, bias=False)
        self.spread = nn.Linear(rank, n, bias=False)
        nn.init.normal_(self.squeeze.weight, std=1.0 / math.sqrt(n))
        nn.init.zeros_(self.spread.weight)
        self.membrane = Membrane(n, cells, field)

    def rates(self, v):
        return self.membrane.rates(v)

    def step(self, v, r, allowed, drive, extra, noisy, generator=None):
        near = r + self.look(r, r, allowed)
        g_excite, g_quiet = self.within.conductances(near)
        if self.tuning is not None:
            gain = 1.0 + torch.tanh(self.tuning(near))
            g_excite, g_quiet = g_excite * gain, g_quiet * gain
        if extra is not None:
            g_excite, g_quiet = g_excite + extra[0], g_quiet + extra[1]
        current = self.spread(F.gelu(self.squeeze(near))) + drive
        return self.membrane.step(v, g_excite, g_quiet, current, noisy, generator)


def senders_between(plan, minimum=1000):
    """The kinds that send from part to part: those with connections across (at least `minimum`
    of them between the two parts), as places in the sending part."""
    out = {}
    for q in range(3):
        for p in range(3):
            if p == q:
                continue
            src, _, _ = plan.edges(q, p, False)
            if len(src) >= minimum:
                out[(q, p)] = np.unique(plan.local[src])
    return out


class EmbodiedHop(nn.Module):
    """A hop's sensing parts and the plan's fibres between parts (the brain's own step is the
    text's BrainHop, shared)."""

    def __init__(self, plan, rank, heads, fields, cells, senders):
        super().__init__()
        self.eye = PartHop(plan, EYE, rank, 1, fields[EYE], cells[EYE])
        self.body = PartHop(plan, BODY, rank, heads, fields[BODY], cells[BODY])
        self.between = nn.ModuleDict()
        self.look_between = nn.ModuleDict()
        for (q, p), sources in senders.items():
            self.between[f"{q}{p}"] = Synapses(plan, False, q, p, sources)
            self.look_between[f"{q}{p}"] = FreeLooking(plan.size[p], plan.size[q], sources, heads=1 if p == EYE else heads)

    def gathered(self, p, r_target, rates, allowed):
        """The conductances the other parts' projection cells open on part p's columns."""
        g_excite = g_quiet = None
        for q in range(3):
            key = f"{q}{p}"
            if key not in self.between:
                continue
            sent = self.look_between[key](r_target, rates[q], allowed[(p, q)])
            e, i = self.between[key].conductances(sent)
            g_excite = e if g_excite is None else g_excite + e
            g_quiet = i if g_quiet is None else g_quiet + i
        return None if g_excite is None else (g_excite, g_quiet)


class LessonColumns:
    """Which columns a beat has, when each is read, and who may look at whom (lostvale
    tools/mind/mind.py's Columns, with the brain's memory first and its group laid out as the
    text's: senses, heard pieces, the eight levels)."""

    def __init__(self, per_thought):
        self.memory = LESSON_THOUGHTS * per_thought
        LESSON_MEMORY = self.memory
        self.eye_count = 2 * 2 * L.RINGS * L.SECTORS
        self.eye_slot = torch.cat([torch.zeros(self.eye_count // 2, dtype=torch.long), torch.full((self.eye_count // 2,), L.SLOT_SIGHT, dtype=torch.long)])
        self.body_count = 2 * L.SEGMENTS
        slots = [0] * LESSON_MEMORY
        levels = [-1] * LESSON_MEMORY
        for slot in (0, 0, 0, L.SLOT_HEARING, L.SLOT_HEARING, L.SLOT_SMELL, L.SLOT_BALANCE, L.SLOT_INNER):
            slots.append(slot)
            levels.append(-1)
        slots += [L.SLOT_WORDS] * LENGTH
        levels += [-1] * LENGTH
        for level, n in enumerate(THOUGHT_LEVELS):
            slots += [level] * n
            levels += [level] * n
        self.brain_slot = torch.tensor(slots, dtype=torch.long)
        self.brain_level = torch.tensor(levels, dtype=torch.long)
        self.brain_count = len(slots)
        self.level_at = [LESSON_MEMORY + SENSE_COLUMNS + LENGTH + sum(THOUGHT_LEVELS[:l]) for l in range(len(THOUGHT_LEVELS))]
        self.counts = (self.eye_count, self.brain_count, self.body_count)
        self._made = {}

    def allowed(self, drive_slot, device, thinking):
        key = (drive_slot, str(device), thinking)
        if key not in self._made:
            self._made[key] = self._make(drive_slot, device, thinking)
        return self._made[key]

    def _make(self, drive_slot, device, thinking):
        slot = [self.eye_slot, self.brain_slot, torch.cat([torch.zeros(L.SEGMENTS, dtype=torch.long), torch.full((L.SEGMENTS,), drive_slot, dtype=torch.long)])]
        looker_slot = list(slot)
        if thinking:
            looker_slot[BRAIN] = torch.where(self.brain_level >= 0, torch.full_like(self.brain_slot, L.SLOTS - 1), self.brain_slot)
        level = [torch.full((self.eye_count,), -1, dtype=torch.long), self.brain_level, torch.full((self.body_count,), -1, dtype=torch.long)]
        driving = [torch.zeros(self.eye_count, dtype=torch.bool), torch.zeros(self.brain_count, dtype=torch.bool),
                   torch.cat([torch.zeros(L.SEGMENTS, dtype=torch.bool), torch.ones(L.SEGMENTS, dtype=torch.bool)])]
        out = {}
        for p in range(3):
            for q in range(3):
                ok = slot[q][None, :] <= looker_slot[p][:, None]
                is_thought = level[q][None, :] >= 0
                same_level = level[q][None, :] == torch.where(driving[p], torch.full_like(level[p], drive_slot), level[p])[:, None]
                ok = torch.where(is_thought, same_level, ok)
                ok = ok & (~driving[q][None, :] | driving[p][:, None])
                out[(p, q)] = torch.zeros(ok.shape).masked_fill(~ok, float("-inf")).to(device)
        # The brain's own sight, in the text's form: the memory sees the memory; the group sees
        # the memory and, of the group, what the rules above allow.
        bb = out[(BRAIN, BRAIN)]
        m = self.memory
        brain = {"mm": torch.zeros(m, m, device=device), "gm": torch.zeros(1, m, device=device), "gg": bb[m:, m:]}
        # Lookers that are the brain's group columns only, for the other parts' fibres into it.
        rows = {(BRAIN, q): out[(BRAIN, q)][m:] for q in (EYE, BODY)}
        return {"parts": out, "brain": brain, "brain_rows": rows}


class Embodiment(nn.Module):
    """What the body adds to the mind (a ConnectomeMind's `body`)."""

    def __init__(self, plan, config, entry, kinds_brain):
        super().__init__()
        from .geometry import part_field
        cells = [np.array([plan.names[g].neurons for g in plan.of_part[p]]) for p in range(3)]
        fields = [part_field(PART_NAMES[p], config.field_modes) if config.ephaptic else None for p in range(3)]
        senders = senders_between(plan)
        self.columns = LessonColumns(MEMORY_PLACES + (LENGTH if config.memory_pieces else 0))
        self.hops = nn.ModuleList(EmbodiedHop(plan, config.rank, config.heads, fields, cells, senders) for _ in range(config.hops))

        def kinds(part, roles):
            return torch.tensor(plan.kinds_of(part, roles), dtype=torch.long)

        self.register_buffer("sight_kinds", kinds(EYE, [SIGHT]))
        self.register_buffer("skin_kinds", kinds(BODY, [TOUCH]))
        self.register_buffer("hurt_kinds", kinds(BODY, [OTHER, TASTE, WARMTH]))
        self.register_buffer("limb_kinds", kinds(BODY, [LIMB]))
        self.register_buffer("hearing_kinds", kinds(BRAIN, [HEARING]))
        self.register_buffer("smell_kinds", kinds(BRAIN, [SMELL]))
        self.register_buffer("inner_sense_kinds", kinds(BRAIN, [TASTE, WARMTH, OTHER, TOUCH]))
        self.register_buffer("brain_out", kinds(BRAIN, [MOTOR, PROJECTION, GLAND]))
        self.register_buffer("body_motor", kinds(BODY, [MOTOR]))
        self.register_buffer("action_mask", torch.tensor(plan.action_mask))
        self.in_sight = nn.Linear(7, len(self.sight_kinds))
        self.in_skin = nn.Linear(3, len(self.skin_kinds))
        self.in_hurt = nn.Linear(3, len(self.hurt_kinds))
        self.in_limb = nn.Linear(2 * L.ACTIONS, len(self.limb_kinds))
        self.in_ear = nn.Linear(L.EAR_INPUTS, len(self.hearing_kinds))
        self.in_balance = nn.Linear(L.BALANCE_INPUTS, len(self.hearing_kinds))
        self.in_nose = nn.Linear(L.NOSE_INPUTS, len(self.smell_kinds))
        self.in_inner = nn.Linear(L.INNER_INPUTS, len(self.inner_sense_kinds))
        for layer in (self.in_sight, self.in_skin, self.in_hurt, self.in_limb, self.in_ear, self.in_balance, self.in_nose, self.in_inner):
            nn.init.normal_(layer.weight, std=1.0 / math.sqrt(layer.in_features))
        # Which column each is, told to every kind of its part.
        self.eye_which = nn.Parameter(torch.randn(self.columns.eye_count, entry) * 0.02)
        self.body_which = nn.Parameter(torch.randn(self.columns.body_count, entry) * 0.02)
        self.sense_which = nn.Parameter(torch.randn(SENSE_COLUMNS, entry) * 0.02)
        self.memory_which = nn.Parameter(torch.randn(L.THOUGHTS_BEFORE + L.RECALLED, entry) * 0.02)
        self.beat_when = nn.Parameter(torch.randn(entry) * 0.02)
        self.tell_eye = nn.Linear(entry, plan.size[EYE], bias=False)
        self.tell_body = nn.Linear(entry, plan.size[BODY], bias=False)
        for layer in (self.tell_eye, self.tell_body):
            nn.init.normal_(layer.weight, std=0.5 / math.sqrt(entry))
        self.to_effort = nn.Linear(len(self.body_motor), L.ACTIONS)
        self.to_brain_motor = nn.Linear(len(self.brain_out), L.BRAIN_MOTORS)


def lesson_forward(mind, batch, slot, thinking, language=1.0, held=1.0, generator=None):
    """A beat of a life through the whole mind. batch: LessonTeacher.batch's dict. -> each
    level's scores [B, 1, n, codes or vocab] and the valence [B, 1] (thinking), the muscles'
    efforts [B, SEGMENTS, ACTIONS] and the brain's motors [B, BRAIN_MOTORS] at `slot`."""
    body = mind.body
    cols = body.columns
    heard = batch["heard"]
    b = heard.shape[0]
    dev = heard.device
    dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else torch.float32
    before, now = batch["senses_before"], batch["senses"]

    # --- the input currents ---
    def patches(eye):          # [B, 2, RINGS, 52] -> [B, 2*RINGS*SECTORS, 7]
        signal = eye[..., :L.SECTORS * 3].reshape(b, 2, L.RINGS, L.SECTORS, 3)
        whole = eye[..., L.SECTORS * 3:].unsqueeze(3).expand(b, 2, L.RINGS, L.SECTORS, 4)
        return torch.cat([signal, whole], -1).reshape(b, -1, 7)

    d_eye = torch.zeros(b, cols.eye_count, mind.plan_sizes[EYE], device=dev, dtype=dt)
    d_eye = d_eye.index_copy(-1, body.sight_kinds, body.in_sight(torch.cat([patches(before["eye"]), patches(now["eye"])], 1)).to(dt))
    d_eye = d_eye + body.tell_eye(body.eye_which).to(dt)
    sensing = torch.zeros(b, L.SEGMENTS, mind.plan_sizes[BODY], device=dev, dtype=dt)
    part = now["body"]
    sensing = sensing.index_copy(-1, body.skin_kinds, body.in_skin(part[..., 0:3]).to(dt))
    sensing = sensing.index_add(-1, body.hurt_kinds, body.in_hurt(part[..., 3:6]).to(dt))
    sensing = sensing.index_add(-1, body.limb_kinds, body.in_limb(part[..., 6:]).to(dt))
    d_body = torch.cat([sensing, torch.zeros_like(sensing)], 1) + body.tell_body(body.body_which).to(dt)
    # brain memory: the two thoughts before and two recalled, at their twelve places (and their pieces)
    LESSON_MEMORY = cols.memory
    memory = batch["memory"]
    d_mem = mind.memory_columns(mind.thought_in(memory.reshape(b, LESSON_THOUGHTS * MEMORY_PLACES, -1)), batch["memory_pieces"], body.memory_which)
    # brain group: the senses' columns, then the text's group (heard pieces, eight levels)
    n_brain = mind.kinds
    senses_cols = torch.zeros(b, SENSE_COLUMNS, n_brain, device=dev, dtype=d_mem.dtype)
    ears = body.in_ear(torch.cat([before["ear"], now["ear"]], 1)).to(senses_cols.dtype)   # left before, right before, left, right
    hk, sk, ik = body.hearing_kinds, body.smell_kinds, body.inner_sense_kinds
    senses_cols[:, 0, hk] = ears[:, 0]
    senses_cols[:, 1, hk] = ears[:, 1]
    senses_cols[:, 2, sk] = body.in_nose(before["nose"]).to(senses_cols.dtype)
    senses_cols[:, 3, hk] = ears[:, 2]
    senses_cols[:, 4, hk] = ears[:, 3]
    senses_cols[:, 5, sk] = body.in_nose(now["nose"]).to(senses_cols.dtype)
    senses_cols[:, 6, hk] = body.in_balance(now["balance"]).to(senses_cols.dtype)
    senses_cols[:, 7, ik] = body.in_inner(now["inner"]).to(senses_cols.dtype)
    senses_cols = senses_cols + mind.tell(body.sense_which + body.beat_when).to(senses_cols.dtype)
    so_far = [s[:, None] for s in batch["so_far"]]
    text_group = mind.group_start(heard[:, None], so_far, torch.zeros(1, dtype=torch.long, device=dev), spoken=batch["targets"][-1][:, None])
    # (a lesson's beat is not a place in a text's stretch: its "when" is the beat's own)
    text_group = text_group - mind.tell(mind.group_when[0]).to(text_group.dtype) + mind.tell(body.beat_when).to(text_group.dtype)
    d_grp = torch.cat([senses_cols[:, None], text_group], 2)                       # [B, 1, 92, N]

    masks = cols.allowed(slot, dev, thinking)
    threshold = torch.tensor(mind_threshold(language), device=dev)
    noisy = mind.training or generator is not None
    state = {"held": torch.tensor(float(held), device=dev), "drive_mem": d_mem, "drive_grp": d_grp, "noisy": noisy, "generator": generator}
    v_eye, v_body = torch.zeros_like(d_eye), torch.zeros_like(d_body)
    v_mem, v_grp = torch.zeros_like(d_mem), torch.zeros_like(d_grp)
    parts = masks["parts"]
    allowed = {(EYE, q): parts[(EYE, q)] for q in range(3)}
    allowed.update({(BODY, q): parts[(BODY, q)] for q in range(3)})
    allowed.update({(BRAIN, q): masks["brain_rows"][(BRAIN, q)] for q in (EYE, BODY)})

    def one_hop(h, v_eye, v_body, v_mem, v_grp):
        """A step of every part: the eyes', the body's and the brain's columns, and the fibres
        between them."""
        hop, ehop = mind.hops[h], body.hops[h]
        r_eye, r_body = ehop.eye.rates(v_eye), ehop.body.rates(v_body)
        r_brain = torch.cat([hop.rates(v_mem), hop.rates(v_grp).reshape(b, LESSON_GROUP, n_brain)], 1)
        rates = {EYE: r_eye, BRAIN: r_brain, BODY: r_body}
        extra_eye = ehop.gathered(EYE, r_eye, rates, allowed)
        extra_body = ehop.gathered(BODY, r_body, rates, allowed)
        extra_brain = ehop.gathered(BRAIN, r_brain[:, LESSON_MEMORY:], rates, allowed)
        new_eye = ehop.eye.step(v_eye, r_eye, parts[(EYE, EYE)], d_eye, extra_eye, noisy, generator)
        new_body = ehop.body.step(v_body, r_body, parts[(BODY, BODY)], d_body, extra_body, noisy, generator)
        hop_state = dict(state)
        if extra_brain is not None:
            hop_state["extra_grp"] = tuple(e.reshape(b, 1, LESSON_GROUP, n_brain) for e in extra_brain)
        v_mem, v_grp = hop(v_mem, v_grp, masks["brain"], threshold, mind._body(h), hop_state)
        return new_eye, new_body, v_mem, v_grp

    again = mind.training and torch.is_grad_enabled()
    for h in range(len(mind.hops)):
        if again:
            # (each hop worked again in the backward pass, its channel noise the same: what one
            # beat of a life keeps for learning is its potentials between hops)
            v_eye, v_body, v_mem, v_grp = checkpoint(one_hop, h, v_eye, v_body, v_mem, v_grp, use_reentrant=False)
        else:
            v_eye, v_body, v_mem, v_grp = one_hop(h, v_eye, v_body, v_mem, v_grp)
    r_grp = mind.final(v_grp)                                                       # [B, 1, 92, N]
    outs, valence = mind.outputs(r_grp[:, :, SENSE_COLUMNS:], list(range(len(THOUGHT_LEVELS))))
    r_body = body.hops[-1].body.rates(v_body)
    effort = torch.sigmoid(body.to_effort(r_body[:, L.SEGMENTS:][..., body.body_motor]).float()) * body.action_mask
    at = cols.level_at[slot] - LESSON_MEMORY
    level_cols = r_grp[:, 0, at:at + THOUGHT_LEVELS[slot]]
    brain_motor = torch.tanh(body.to_brain_motor(level_cols[..., body.brain_out].mean(1)).float())
    return outs, valence, effort, brain_motor


def mind_threshold(language):
    from .connectome import share_threshold
    return share_threshold(language)


SHARE_BINS = 8


def share_bin(language):
    """Which of the bins of language share (0.3 .. 1) a lesson's person is in."""
    return int(min(SHARE_BINS - 1, max(0, (float(language) - 0.3) / 0.7 * SHARE_BINS)))


def bin_share(b):
    return 0.3 + 0.7 * (b + 0.5) / SHARE_BINS


class LessonDraw:
    """Draws lesson batches as the game's trainer does: thinking or driving, a person's language
    share bin, beats, and among thinking beats more of those that lean on who the person is, on
    words heard and on a memory recalled than come by chance."""

    def __init__(self, files, rng, batch=8, thinking=0.85, own=0.3, recalling=0.15, asked=0.15):
        self.sets = [L.Lessons(f) for f in files]
        self.rng, self.batch, self.thinking = rng, batch, thinking
        self.own, self.recalling, self.asked = own, recalling, asked
        self.bins, self.interest = [], []
        for s in self.sets:
            bins = [[] for _ in range(SHARE_BINS)]
            for l in range(s.lessons):
                bins[share_bin(s.language[l])].append(l)
            self.bins.append(bins)
            ints = []
            for pairs in s.interest():
                by = [[] for _ in range(SHARE_BINS)]
                for l, b in pairs:
                    by[share_bin(s.language[l])].append((l, b))
                ints.append(by)
            self.interest.append(ints)

    def draw(self):
        """-> (lessons, picks, slot, thinking, language share)."""
        rng = self.rng
        k = int(rng.integers(len(self.sets)))
        s = self.sets[k]
        thinking = bool(rng.random() < self.thinking)
        slot = int(rng.integers(L.SLOTS))
        live = [b for b in range(SHARE_BINS) if self.bins[k][b]]
        at = int(live[int(rng.integers(len(live)))])
        people = self.bins[k][at]
        picks = [(int(people[int(rng.integers(len(people)))]), int(rng.integers(1 if thinking else 2, s.beats))) for _ in range(self.batch)]
        if thinking:
            own, recalling, asked = (x[at] for x in self.interest[k])
            for i in range(self.batch):
                u = rng.random()
                if u < self.own and own:
                    picks[i] = own[int(rng.integers(len(own)))]
                elif u < self.own + self.recalling and recalling:
                    picks[i] = recalling[int(rng.integers(len(recalling)))]
                elif u < self.own + self.recalling + self.asked and asked:
                    picks[i] = asked[int(rng.integers(len(asked)))]
        return s, picks, slot, thinking, bin_share(at)


def driven_motors(device):
    """Which of the brain's motors a driving batch teaches (all but the voice and the jaw, which
    a thinking batch does: whether the thought is said)."""
    d = torch.ones(L.BRAIN_MOTORS, device=device)
    d[L.VOICE] = 0.0
    d[L.JAW] = 0.0
    return d


def lesson_loss(mind, teacher, lessons, picks, slot, thinking, share, corrupt=True):
    """One lesson batch through the mind -> (loss, stats). Thinking: the thought's code length
    (nats a piece, as the text's) and whether it is said; driving: the muscles' efforts and the
    brain's motors at the slot."""
    from .train_mind import code_length
    batch = teacher.batch(lessons, picks, slot, thinking, corrupt)
    driven = driven_motors(batch["heard"].device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outs, _, effort, brain_motor = lesson_forward(mind, batch, slot, thinking, language=share)
    n = len(picks)
    if thinking:
        targets = [t[:, None] for t in batch["targets"]]
        fill = batch["fill"][:, None]
        from .train_mind import text_nats
        pieces = (~fill).sum()
        nats = text_nats(mind, outs, targets, fill).sum() / pieces
        thinking = code_length(outs[:-1], targets[:-1], fill).sum() / pieces if mind.config.spoken else 0.0
        said = (((brain_motor - batch["brain_motor"]) * (1.0 - driven)) ** 2).sum() / (2.0 * n)
        right = [float((o.argmax(-1) == t).float().mean()) for o, t in zip(outs, targets)]
        return nats + 0.1 * thinking + said, {"lesson_nats": float(nats), "lesson_thinking": float(thinking), "lesson_said": float(said), "lesson_right": right}
    efforts = F.mse_loss(effort, batch["effort"]) * 20.0
    motors = (((brain_motor - batch["brain_motor"]) * driven) ** 2).sum() / (driven.sum() * n)
    return 2.0 * (efforts + motors), {"lesson_effort": float(efforts / 20.0), "lesson_motor": float(motors)}


@torch.no_grad()
def lesson_test(mind, teacher, lessons, count=256, batch=8, seed=3):
    """On lessons it has never lived: the thoughts' nats a piece and each level's share right,
    whether it says what it should, and its muscles' and brain motors' mean error at every slot."""
    rng = np.random.default_rng(seed)
    was = mind.training
    mind.eval()
    nats = said_right = said_n = 0.0
    effort_err = motor_err = 0.0
    right = np.zeros(len(THOUGHT_LEVELS))
    rounds = max(1, count // batch)
    driven = driven_motors(teacher.device)
    for r in range(rounds):
        people = rng.integers(0, lessons.lessons, batch)
        picks = [(int(p), int(rng.integers(2, lessons.beats))) for p in people]
        share = float(np.mean([bin_share(share_bin(lessons.language[l])) for l, _ in picks]))
        b = teacher.batch(lessons, picks, 0, True, corrupt=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs, _, _, motor = lesson_forward(mind, b, 0, True, language=share)
        targets = [t[:, None] for t in b["targets"]]
        fill = b["fill"][:, None]
        from .train_mind import text_nats
        nats += float(text_nats(mind, outs, targets, fill).sum() / (~fill).sum())
        right += np.array([float((o.argmax(-1) == t).float().mean()) for o, t in zip(outs, targets)])
        said_right += float(((motor[:, L.VOICE] > 0.5) == (b["brain_motor"][:, L.VOICE] > 0.5)).float().sum())
        said_n += batch
        slot = r % L.SLOTS
        b = teacher.batch(lessons, picks, slot, False, corrupt=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, effort, motor = lesson_forward(mind, b, slot, False, language=share)
        effort_err += float((effort - b["effort"]).abs().mean())
        motor_err += float(((motor - b["brain_motor"]) * driven).abs().sum() / (driven.sum() * batch))
    mind.train(was)
    return {"lesson_test_nats": nats / rounds, "lesson_test_right": (right / rounds).tolist(), "said_right": said_right / max(1.0, said_n),
            "effort_error": effort_err / rounds, "motor_error": motor_err / rounds}
