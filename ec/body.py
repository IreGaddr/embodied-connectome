"""The body: the Embodied Connectome's eyes, nerve cord, senses, and motors rooted in
headless Ragnavoxel physiology (ec/lessons.py), sharing the exact same FlyEM brain hops
(`ConnectomeMind.hops`) as the text mind.

Fixes over the original setup:
  1. ZERO leakage on spoken pieces: spoken columns use a strict lower-triangular causal mask
     and never attend to the target thought's NCM codes or future spoken tokens.
  2. True arXiv:2610.14162 block-causal attention across the 8 NCM concept levels (level k
     attends to senses, memories, heard words, and all coarser levels 0..k).
  3. Active Hop 0: eye, body, and brain potentials initialize at their sensory/input
     depolarization instead of zero, eliminating dead Hop 0 and 90% neuron saturation.
  4. Fast axonal cross-part communication + exact FlyEM projection-cell synapses between
     eye <-> brain and body <-> brain.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import lessons as L
from .biophysics import Membrane
from .codec import LENGTH, LEVELS, shrink
from .connectome import AxonalAttention, Synapses, share_threshold
from .lessons import MEMORY_PLACES
from .plan import (
    BODY, BRAIN, EYE, GLAND, HEARING, INNER, LIMB, MOTOR, OTHER, PART_NAMES,
    PROJECTION, SIGHT, SMELL, TASTE, TOUCH, WARMTH,
)

SENSE_COLUMNS = 8
LESSON_THOUGHTS = L.THOUGHTS_BEFORE + L.RECALLED    # 4 remembered/recalled thoughts
NCM_COLS = sum(LEVELS)                              # 60 concept columns (1,2,3,4,6,8,12,24)


class CrossPartLooking(nn.Module):
    """Gather projection-cell firing rates from a source part onto a target part via fused
    attention, constrained strictly to the FlyEM cross-part projection cell kinds."""

    def __init__(self, n_target, n_source, sources, heads=4, width=32):
        super().__init__()
        self.heads, self.width = heads, width
        self.ask = nn.Linear(n_target, heads * width, bias=False)
        self.answer = nn.Linear(n_source, heads * width, bias=False)
        nn.init.normal_(self.ask.weight, std=1.0 / math.sqrt(n_target))
        nn.init.normal_(self.answer.weight, std=1.0 / math.sqrt(n_source))
        self.register_buffer("sources", torch.as_tensor(sources, dtype=torch.long))
        self.share = nn.Parameter(torch.full((heads, len(sources)), 1.0 / heads))

    def forward(self, r_target, r_source, allowed_bool):
        """r_target [B, Tt, Nt], r_source [B, Ts, Ns], allowed_bool [Tt, Ts] -> [B, Tt, len(sources)]."""
        b, tt, _ = r_target.shape
        ts = r_source.shape[1]
        q = self.ask(r_target).view(b, tt, self.heads, self.width).transpose(1, 2)
        k = self.answer(r_source).view(b, ts, self.heads, self.width).transpose(1, 2)
        sees = allowed_bool.any(-1)                                                 # [Tt]
        safe_mask = torch.where(sees[:, None], allowed_bool, torch.ones_like(allowed_bool))
        scores = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(self.width))
        scores = scores.masked_fill(~safe_mask[None, None], float("-inf"))
        a = torch.softmax(scores.float(), dim=-1).to(q.dtype) * sees[None, None, :, None].to(q.dtype)
        sent = r_source[..., self.sources]
        share = self.share.to(sent.dtype)
        out = None
        for h in range(self.heads):
            part = (a[:, h] @ sent) * share[h]
            out = part if out is None else out + part
        return out


class PartHop(nn.Module):
    """One living biophysical step for a sensory/motor part (optic lobe or ventral nerve cord)."""

    def __init__(self, plan, part, rank, heads, d_attn, depth, field, cells):
        super().__init__()
        n = plan.size[part]
        self.part = part
        self.within = Synapses(plan, False, part, part)
        tuners = np.unique(plan.local[plan.edges(part, part, True)[0]])
        self.tuning = Synapses(plan, True, part, part) if len(tuners) else None
        self.attn = AxonalAttention(n, d_attn=d_attn, heads=heads, depth=depth)
        self.gate = nn.Linear(n, rank, bias=False)
        self.up = nn.Linear(n, rank, bias=False)
        self.down = nn.Linear(rank, n, bias=False)
        nn.init.normal_(self.gate.weight, std=1.0 / math.sqrt(n))
        nn.init.normal_(self.up.weight, std=1.0 / math.sqrt(n))
        nn.init.normal_(self.down.weight, std=0.02 / math.sqrt(2 * depth))
        self.membrane = Membrane(n, cells, field)

    def rates(self, v):
        return self.membrane.rates(v)

    def step(self, v, r, allowed_bool, extra, noisy, generator=None):
        d1 = r - r.mean(dim=-1, keepdim=True)
        h1 = d1 * torch.rsqrt(d1.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5).to(r.dtype)
        v_mid = v + self.attn.forward_seq(h1, attn_mask=allowed_bool, is_causal=False)
        r2 = self.rates(v_mid)
        d2 = r2 - r2.mean(dim=-1, keepdim=True)
        h2 = d2 * torch.rsqrt(d2.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5).to(r2.dtype)
        g_excite, g_quiet = self.within.conductances(r2)
        if self.tuning is not None:
            gain = 1.0 + torch.tanh(self.tuning(r2))
            g_excite, g_quiet = g_excite * gain, g_quiet * gain
        if extra is not None:
            g_excite, g_quiet = g_excite + extra[0], g_quiet + extra[1]
        current = self.down(F.silu(self.gate(h2)) * self.up(h2))
        return v_mid + self.membrane.step(torch.zeros_like(v_mid), g_excite, g_quiet, current, noisy, generator)


def senders_between(plan, minimum=1000):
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
    """Sensory/motor parts and FlyEM inter-part projection fibres for one hop."""

    def __init__(self, plan, rank, heads, depth, fields, cells, senders):
        super().__init__()
        self.eye = PartHop(plan, EYE, min(rank, 64), 2, 64, depth, fields[EYE], cells[EYE])
        self.body = PartHop(plan, BODY, min(rank, 96), 2, 128, depth, fields[BODY], cells[BODY])
        self.between = nn.ModuleDict()
        self.look_between = nn.ModuleDict()
        for (q, p), sources in senders.items():
            self.between[f"{q}{p}"] = Synapses(plan, False, q, p, sources)
            self.look_between[f"{q}{p}"] = CrossPartLooking(plan.size[p], plan.size[q], sources, heads=1 if p == EYE else 4)

    def gathered(self, p, r_target, rates, allowed):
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
    """Layout and strict attention masks for one beat of a headless Ragnavoxel life.

    Brain column layout (total = memory_cols + 8 + 24 + 60 + 24):
      1. memory       LESSON_THOUGHTS * (MEMORY_PLACES + LENGTH) = 144 cols (slot 0)
      2. senses       8 cols (ears before/now, nose before/now, balance, inner)
      3. heard        24 cols (words heard in the beat, slot 0)
      4. ncm_levels   60 cols (8 NCM concept levels 1,2,3,4,6,8,12,24) -> STRICT BLOCK-CAUSAL
      5. spoken       24 cols (shifted target pieces) -> STRICT CAUSAL (zero future leakage,
                      never sees ncm_levels!)
    """

    def __init__(self):
        self.per_memory = MEMORY_PLACES + LENGTH                                    # 36
        self.memory = LESSON_THOUGHTS * self.per_memory                             # 144
        self.eye_count = 2 * 2 * L.RINGS * L.SECTORS                                # 768
        self.eye_slot = torch.cat([
            torch.zeros(self.eye_count // 2, dtype=torch.long),
            torch.full((self.eye_count // 2,), L.SLOT_SIGHT, dtype=torch.long),
        ])
        self.body_count = 2 * L.SEGMENTS                                            # 34

        slots, levels, is_spoken = [], [], []
        # 1. memory
        slots += [0] * self.memory
        levels += [-1] * self.memory
        is_spoken += [False] * self.memory
        # 2. senses (8)
        self.senses_at = len(slots)
        for s in (0, 0, 0, L.SLOT_HEARING, L.SLOT_HEARING, L.SLOT_SMELL, L.SLOT_BALANCE, L.SLOT_INNER):
            slots.append(s)
            levels.append(-1)
            is_spoken.append(False)
        # 3. heard (24)
        self.heard_at = len(slots)
        slots += [L.SLOT_WORDS] * LENGTH
        levels += [-1] * LENGTH
        is_spoken += [False] * LENGTH
        # 4. NCM concept levels (60)
        self.ncm_at = len(slots)
        self.level_at = []
        for lv, n in enumerate(LEVELS):
            self.level_at.append(len(slots))
            slots += [lv] * n
            levels += [lv] * n
            is_spoken += [False] * n
        # 5. spoken pieces (24)
        self.spoken_at = len(slots)
        slots += [L.SLOTS - 1] * LENGTH
        levels += [-1] * LENGTH
        is_spoken += [True] * LENGTH

        self.brain_slot = torch.tensor(slots, dtype=torch.long)
        self.brain_level = torch.tensor(levels, dtype=torch.long)
        self.brain_spoken = torch.tensor(is_spoken, dtype=torch.bool)
        self.brain_count = len(slots)
        self.counts = (self.eye_count, self.brain_count, self.body_count)
        self._made = {}

    def allowed(self, drive_slot, device, thinking):
        key = (drive_slot, str(device), thinking)
        if key not in self._made:
            self._made[key] = self._make(drive_slot, device, thinking)
        return self._made[key]

    def _make(self, drive_slot, device, thinking):
        slot = [
            self.eye_slot,
            self.brain_slot,
            torch.cat([torch.zeros(L.SEGMENTS, dtype=torch.long), torch.full((L.SEGMENTS,), drive_slot, dtype=torch.long)]),
        ]
        looker_slot = list(slot)
        if thinking:
            # When thinking, NCM levels and spoken columns see all senses of the beat.
            looker_slot[BRAIN] = torch.where(
                (self.brain_level >= 0) | self.brain_spoken,
                torch.full_like(self.brain_slot, L.SLOTS - 1),
                self.brain_slot,
            )
        level = [
            torch.full((self.eye_count,), -1, dtype=torch.long),
            self.brain_level,
            torch.full((self.body_count,), -1, dtype=torch.long),
        ]
        spoken = [
            torch.zeros(self.eye_count, dtype=torch.bool),
            self.brain_spoken,
            torch.zeros(self.body_count, dtype=torch.bool),
        ]
        driving = [
            torch.zeros(self.eye_count, dtype=torch.bool),
            torch.zeros(self.brain_count, dtype=torch.bool),
            torch.cat([torch.zeros(L.SEGMENTS, dtype=torch.bool), torch.ones(L.SEGMENTS, dtype=torch.bool)]),
        ]
        out = {}
        for p in range(3):
            for q in range(3):
                # Causal by heartbeat slot
                ok = slot[q][None, :] <= looker_slot[p][:, None]
                # NCM concept columns (level[q] >= 0):
                #   - NCM looker sees strictly block-causal levels: level[q] <= level[p]
                #   - Driving body columns see levels up to drive_slot: level[q] <= drive_slot
                #   - Non-NCM / spoken lookers NEVER see NCM concept columns (zero leakage!)
                q_is_ncm = level[q][None, :] >= 0
                p_max_lv = torch.where(driving[p], torch.full_like(level[p], drive_slot), level[p])
                ncm_ok = (p_max_lv[:, None] >= 0) & (level[q][None, :] <= p_max_lv[:, None])
                ok = torch.where(q_is_ncm, ncm_ok, ok)
                # Spoken columns (spoken[q]): ONLY spoken columns may look at spoken columns,
                # and ONLY STRICTLY CAUSALLY (col_q <= col_p)! Zero future leakage!
                q_is_spoken = spoken[q][None, :]
                if p == BRAIN and q == BRAIN:
                    idx = torch.arange(self.brain_count)
                    spoken_ok = spoken[p][:, None] & (idx[None, :] <= idx[:, None])
                else:
                    spoken_ok = torch.zeros_like(ok)
                ok = torch.where(q_is_spoken, spoken_ok, ok)
                # Driving body columns are seen only by driving body columns
                ok = ok & (~driving[q][None, :] | driving[p][:, None])
                # Ensure every row has at least self-attention when p == q
                if p == q:
                    ok = ok | torch.eye(ok.shape[0], dtype=torch.bool)
                out[(p, q)] = ok.to(device)
        return out


class Embodiment(nn.Module):
    """Sensory organs, nerve cord, and motor readouts attached to `ConnectomeMind.body`."""

    def __init__(self, plan, config, entry, kinds_brain):
        super().__init__()
        from .geometry import HUMAN_OUT, load_human_geometry, part_field
        use_human = getattr(config, "human_geometry", False) and HUMAN_OUT.exists()
        if use_human:
            hgs = [load_human_geometry(PART_NAMES[p], config.field_modes) for p in range(3)]
            fields = [hgs[p]["field"] if config.ephaptic else None for p in range(3)]
            cells = [np.sqrt(np.maximum(hgs[p]["human_cells"].astype(np.float64), 1.0) /
                             np.median(np.maximum(hgs[p]["human_cells"].astype(np.float64), 1.0))) * 20.0
                     for p in range(3)]
        else:
            cells = [np.array([plan.names[g].neurons for g in plan.of_part[p]]) for p in range(3)]
            fields = [part_field(PART_NAMES[p], config.field_modes) if config.ephaptic else None for p in range(3)]
        senders = senders_between(plan)
        self.columns = LessonColumns()
        self.hops = nn.ModuleList(
            EmbodiedHop(plan, config.rank, config.heads, config.hops, fields, cells, senders)
            for _ in range(config.hops)
        )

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
        for layer in (self.in_sight, self.in_skin, self.in_hurt, self.in_limb,
                      self.in_ear, self.in_balance, self.in_nose, self.in_inner):
            nn.init.normal_(layer.weight, std=0.5 / math.sqrt(layer.in_features))
            nn.init.zeros_(layer.bias)
        self.eye_which = nn.Parameter(torch.randn(self.columns.eye_count, entry) * 0.02)
        self.body_which = nn.Parameter(torch.randn(self.columns.body_count, entry) * 0.02)
        self.sense_which = nn.Parameter(torch.randn(SENSE_COLUMNS, entry) * 0.02)
        self.memory_which = nn.Parameter(torch.randn(LESSON_THOUGHTS, entry) * 0.02)
        self.memory_place = nn.Parameter(torch.randn(MEMORY_PLACES, entry) * 0.02)
        self.memory_word_place = nn.Parameter(torch.randn(LENGTH, entry) * 0.02)
        self.heard_pos = nn.Parameter(torch.randn(LENGTH, entry) * 0.02)
        self.spoken_pos = nn.Parameter(torch.randn(LENGTH, entry) * 0.02)
        self.tell_eye = nn.Linear(entry, plan.size[EYE], bias=False)
        self.tell_body = nn.Linear(entry, plan.size[BODY], bias=False)
        self.tell_sense = nn.Linear(entry, kinds_brain, bias=False)
        for layer in (self.tell_eye, self.tell_body, self.tell_sense):
            nn.init.normal_(layer.weight, std=0.5 / math.sqrt(entry))
        self.to_effort = nn.Linear(len(self.body_motor), L.ACTIONS)
        self.to_brain_motor = nn.Linear(len(self.brain_out), L.BRAIN_MOTORS)


def lesson_forward(mind, batch, slot, thinking, language=1.0, held=1.0, generator=None):
    """Run one beat of a Ragnavoxel life through eyes, body, and the shared FlyEM brain.
    Returns (code_logits [8], piece_logits [B, 24, vocab], effort [B, 17, 26], brain_motor [B, 10])."""
    body = mind.body
    cols = body.columns
    heard = batch["heard"]
    b = heard.shape[0]
    dev = heard.device
    dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else torch.float32
    before, now = batch["senses_before"], batch["senses"]

    def patches(eye):
        signal = eye[..., :L.SECTORS * 3].reshape(b, 2, L.RINGS, L.SECTORS, 3)
        whole = eye[..., L.SECTORS * 3:].unsqueeze(3).expand(b, 2, L.RINGS, L.SECTORS, 4)
        return torch.cat([signal, whole], -1).reshape(b, -1, 7)

    # Initial depolarization for eyes and body (active from Hop 0!)
    v_eye = torch.zeros(b, cols.eye_count, mind.plan_sizes[EYE], device=dev, dtype=dt)
    v_eye = v_eye.index_copy(-1, body.sight_kinds, body.in_sight(torch.cat([patches(before["eye"]), patches(now["eye"])], 1)).to(dt))
    v_eye = v_eye + body.tell_eye(body.eye_which).to(dt)

    sensing = torch.zeros(b, L.SEGMENTS, mind.plan_sizes[BODY], device=dev, dtype=dt)
    part = now["body"]
    sensing = sensing.index_copy(-1, body.skin_kinds, body.in_skin(part[..., 0:3]).to(dt))
    sensing = sensing.index_add(-1, body.hurt_kinds, body.in_hurt(part[..., 3:6]).to(dt))
    sensing = sensing.index_add(-1, body.limb_kinds, body.in_limb(part[..., 6:]).to(dt))
    v_body = torch.cat([sensing, torch.zeros_like(sensing)], 1) + body.tell_body(body.body_which).to(dt)

    # Brain columns: [memory (144), senses (8), heard (24), ncm_levels (60), spoken (24)]
    # 1. memory
    mem_lat = mind.thought_in(batch["memory"].reshape(b, LESSON_THOUGHTS, MEMORY_PLACES, -1))
    mem_lat = mem_lat + body.memory_which[None, :, None, :] + body.memory_place[None, None, :, :]
    mem_w = mind.word(batch["memory_pieces"]) + body.memory_which[None, :, None, :] + body.memory_word_place[None, None, :, :]
    mem_emb = torch.cat([mem_lat, mem_w], dim=2).reshape(b, cols.memory, -1)
    v_mem = mind._enter_brain(mem_emb).to(dt)

    # 2. brain senses (8 cols)
    v_senses = torch.zeros(b, SENSE_COLUMNS, mind.kinds, device=dev, dtype=dt)
    ears = body.in_ear(torch.cat([before["ear"], now["ear"]], 1)).to(dt)
    hk, sk, ik = body.hearing_kinds, body.smell_kinds, body.inner_sense_kinds
    v_senses[:, 0, hk] = ears[:, 0]
    v_senses[:, 1, hk] = ears[:, 1]
    v_senses[:, 2, sk] = body.in_nose(before["nose"]).to(dt)
    v_senses[:, 3, hk] = ears[:, 2]
    v_senses[:, 4, hk] = ears[:, 3]
    v_senses[:, 5, sk] = body.in_nose(now["nose"]).to(dt)
    v_senses[:, 6, hk] = body.in_balance(now["balance"]).to(dt)
    v_senses[:, 7, ik] = body.in_inner(now["inner"]).to(dt)
    v_senses = v_senses + body.tell_sense(body.sense_which).to(dt)

    # 3. heard (24 cols)
    v_heard = mind._enter_brain(mind.word(heard) + body.heard_pos[None]).to(dt)

    # 4. NCM concept levels (60 cols)
    v_ncm, _ = mind.concept_inputs(batch["so_far"])
    v_ncm = v_ncm.to(dt)

    # 5. spoken pieces (24 cols, shifted by 1 so col j predicts piece j from pieces < j)
    shifted = torch.cat([heard[:, -1:], batch["piece_targets"][:, :-1]], dim=1)
    v_spoken = mind._enter_brain(mind.word(shifted) + body.spoken_pos[None]).to(dt)

    v_brain = torch.cat([v_mem, v_senses, v_heard, v_ncm, v_spoken], dim=1)         # [B, 260, kinds]

    allowed = cols.allowed(slot, dev, thinking)
    threshold = torch.as_tensor(share_threshold(language), device=dev)
    noisy = mind.training or generator is not None
    state = {"held": torch.as_tensor(float(held), device=dev), "noisy": noisy, "generator": generator}

    def one_hop(h, ve, vb, vr):
        hop, ehop = mind.hops[h], body.hops[h]
        re, rb, rr = ehop.eye.rates(ve), ehop.body.rates(vb), hop.rates(vr)
        rates = {EYE: re, BRAIN: rr, BODY: rb}
        extra_eye = ehop.gathered(EYE, re, rates, allowed)
        extra_body = ehop.gathered(BODY, rb, rates, allowed)
        extra_brain = ehop.gathered(BRAIN, rr, rates, allowed)
        new_eye = ehop.eye.step(ve, re, allowed[(EYE, EYE)], extra_eye, noisy, generator)
        new_body = ehop.body.step(vb, rb, allowed[(BODY, BODY)], extra_body, noisy, generator)
        new_brain = hop.forward_seq(vr, attn_mask=allowed[(BRAIN, BRAIN)], is_causal=False,
                                    threshold=threshold, pattern=mind._body(h), pattern_state=state,
                                    extra=extra_brain)
        return new_eye, new_body, new_brain

    again = mind.training and torch.is_grad_enabled()
    for h in range(len(mind.hops)):
        if again:
            v_eye, v_body, v_brain = checkpoint(one_hop, h, v_eye, v_body, v_brain, use_reentrant=False)
        else:
            v_eye, v_body, v_brain = one_hop(h, v_eye, v_body, v_brain)

    r_brain = mind.final_rates(v_brain)
    h_ncm = mind.read_norm(mind.read(r_brain[:, cols.ncm_at:cols.spoken_at]))
    code_outs, at = [], 0
    for lv, n in enumerate(LEVELS):
        code_outs.append(mind.to_codes[lv](h_ncm[:, at:at + n]))
        at += n
    h_spoken = mind.read_norm(mind.read(r_brain[:, cols.spoken_at:]))
    piece_logits = mind.to_pieces(h_spoken)

    r_body = body.hops[-1].body.rates(v_body)
    effort = torch.sigmoid(body.to_effort(r_body[:, L.SEGMENTS:][..., body.body_motor]).float()) * body.action_mask
    lv_at = cols.level_at[slot]
    level_cols = r_brain[:, lv_at:lv_at + LEVELS[slot]]
    brain_motor = torch.tanh(body.to_brain_motor(level_cols[..., body.brain_out].mean(1)).float())
    return code_outs, piece_logits, effort, brain_motor


SHARE_BINS = 8


def share_bin(language):
    return int(min(SHARE_BINS - 1, max(0, (float(language) - 0.3) / 0.7 * SHARE_BINS)))


def bin_share(b):
    return 0.3 + 0.7 * (b + 0.5) / SHARE_BINS


class LessonDraw:
    def __init__(self, files, rng, batch=4, thinking=0.85, own=0.3, recalling=0.15, asked=0.15):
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
    d = torch.ones(L.BRAIN_MOTORS, device=device)
    d[L.VOICE] = 0.0
    d[L.JAW] = 0.0
    return d


def lesson_loss(mind, teacher, lessons, picks, slot, thinking, share, corrupt=True):
    batch = teacher.batch(lessons, picks, slot, thinking, corrupt)
    driven = driven_motors(batch["heard"].device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        code_outs, piece_logits, effort, brain_motor = lesson_forward(mind, batch, slot, thinking, language=share)
    n = len(picks)
    if thinking:
        fill = batch["fill"]
        ce_tok = F.cross_entropy(piece_logits.float().reshape(-1, piece_logits.shape[-1]),
                                 batch["piece_targets"].reshape(-1), reduction="none").view(n, LENGTH)
        ce_tok = ce_tok.masked_fill(fill, 0.0)
        pieces_count = (~fill).sum().clamp_min(1)
        nats = ce_tok.sum() / pieces_count
        code_ce = sum(
            F.cross_entropy(o.float().reshape(-1, o.shape[-1]), t.reshape(-1))
            for o, t in zip(code_outs, batch["code_targets"])
        ) / len(code_outs)
        said = (((brain_motor - batch["brain_motor"]) * (1.0 - driven)) ** 2).sum() / (2.0 * n)
        right = [float((o.argmax(-1) == t).float().mean()) for o, t in zip(code_outs, batch["code_targets"])]
        tok_right = float(((piece_logits.argmax(-1) == batch["piece_targets"])[~fill]).float().mean())
        return nats + 0.25 * code_ce + said, {
            "lesson_nats": float(nats.detach()),
            "lesson_code_ce": float(code_ce.detach()),
            "lesson_said": float(said.detach()),
            "lesson_right": right + [tok_right],
        }
    efforts = F.mse_loss(effort, batch["effort"]) * 20.0
    motors = (((brain_motor - batch["brain_motor"]) * driven) ** 2).sum() / (driven.sum() * n)
    return 2.0 * (efforts + motors), {"lesson_effort": float(efforts.detach() / 20.0), "lesson_motor": float(motors.detach())}


@torch.no_grad()
def lesson_test(mind, teacher, lessons, count=128, batch=4, seed=3):
    rng = np.random.default_rng(seed)
    was = mind.training
    mind.eval()
    nats = code_ce_sum = said_right = said_n = 0.0
    effort_err = motor_err = 0.0
    right = np.zeros(len(LEVELS) + 1)
    rounds = max(1, count // batch)
    driven = driven_motors(teacher.device)
    for r in range(rounds):
        people = rng.integers(0, lessons.lessons, batch)
        picks = [(int(p), int(rng.integers(2, lessons.beats))) for p in people]
        share = float(np.mean([bin_share(share_bin(lessons.language[l])) for l, _ in picks]))
        b = teacher.batch(lessons, picks, 0, True, corrupt=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            code_outs, piece_logits, _, motor = lesson_forward(mind, b, 0, True, language=share)
        fill = b["fill"]
        ce_tok = F.cross_entropy(piece_logits.float().reshape(-1, piece_logits.shape[-1]),
                                 b["piece_targets"].reshape(-1), reduction="none").view(batch, LENGTH)
        ce_tok = ce_tok.masked_fill(fill, 0.0)
        nats += float(ce_tok.sum() / (~fill).sum().clamp_min(1))
        code_ce_sum += float(sum(
            F.cross_entropy(o.float().reshape(-1, o.shape[-1]), t.reshape(-1))
            for o, t in zip(code_outs, b["code_targets"])
        ) / len(code_outs))
        r_codes = [float((o.argmax(-1) == t).float().mean()) for o, t in zip(code_outs, b["code_targets"])]
        r_tok = float(((piece_logits.argmax(-1) == b["piece_targets"])[~fill]).float().mean())
        right += np.array(r_codes + [r_tok])
        said_right += float(((motor[:, L.VOICE] > 0.5) == (b["brain_motor"][:, L.VOICE] > 0.5)).float().sum())
        said_n += batch
        slot = r % L.SLOTS
        b = teacher.batch(lessons, picks, slot, False, corrupt=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, effort, motor = lesson_forward(mind, b, slot, False, language=share)
        effort_err += float((effort - b["effort"]).abs().mean())
        motor_err += float(((motor - b["brain_motor"]) * driven).abs().sum() / (driven.sum() * batch))
    mind.train(was)
    return {
        "lesson_test_nats": nats / rounds,
        "lesson_test_code_ce": code_ce_sum / rounds,
        "lesson_test_right": (right / rounds).tolist(),
        "said_right": said_right / max(1.0, said_n),
        "effort_error": effort_err / rounds,
        "motor_error": motor_err / rounds,
    }
