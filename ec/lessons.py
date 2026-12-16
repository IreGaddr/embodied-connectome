"""Lives lived in Ragnavoxel, for the Embodied Connectome to learn from.

`rvmind lessons` (LostVale's ragnavoxel/tools/rvmind, run headless) makes stretches of a life out
of the game's curriculum: a person somewhere, what their eyes, ears, nose, skin, muscles, balance
and insides reported beat by beat through the engine's own organ models (Retina, Ear, Nose,
Touch, the vitals and the heartbeat), the words they heard, what they thought, what came to mind,
whether they said it aloud, and what their body did at each slot of every beat. The file format
is rvmind's (version 3, its tools/rvmind/Main.cpp header); this reader is LostVale's
tools/mind/rvml.py.

A lesson is taught two ways (ec/body.py), as the game's mind is:

  thinking  a beat's thought (its seven levels of concept codes and its 24 word pieces, by the
            Embodied Connectome's own tokenizer and codec) from the beat's senses and the beat
            before's, the words heard in it, the two thoughts before and the two recalled; and
            whether it is said aloud (the voice and jaw motors);
  driving   the body's doing at one slot of a beat (every muscle group's effort and the brain's
            motors: gaze, blink, brow, smile, walk, turn, sniff), knowing only what has reached
            the mind by that slot, the thought about the beat before in the making.
"""
import struct
from pathlib import Path

import numpy as np
import torch

from .codec import LENGTH, LEVELS, shrink

RINGS, SECTORS = 12, 16
EYE_COLUMNS, EYE_INPUTS = 2 * RINGS, SECTORS * 3 + 4
SEGMENTS, ACTIONS = 17, 26
BODY_INPUTS = 6 + 2 * ACTIONS
EAR_INPUTS, NOSE_INPUTS, BALANCE_INPUTS, INNER_INPUTS = 40, 34, 7, 16
BRAIN_MOTORS = 10
SENSE_NUMBERS = EYE_COLUMNS * EYE_INPUTS + SEGMENTS * BODY_INPUTS + 2 * EAR_INPUTS + NOSE_INPUTS + BALANCE_INPUTS + INNER_INPUTS
MOTOR_NUMBERS = SEGMENTS * ACTIONS + BRAIN_MOTORS
SLOTS = 8
SLOT_INNER, SLOT_TOUCH, SLOT_BALANCE, SLOT_HEARING, SLOT_SIGHT, SLOT_WORDS, SLOT_SMELL = 0, 0, 0, 1, 2, 0, 4
VOICE, JAW = 3, 6                     # MindSenses.hpp's BrainMotor
MEMORY_PLACES = 12
THOUGHTS_BEFORE, RECALLED = 2, 2


class Lessons:
    """kind, language [lessons]; facts; gap, period, aloud [lessons, beats]; heard, thought,
    recalled0, recalled1 (lists of lists of str); senses [lessons, beats, SENSE_NUMBERS] int16;
    motor [lessons, beats, SLOTS, MOTOR_NUMBERS] int8. The senses and motor rows stay in the
    file's mapped pages (np.memmap views), read as batches take them."""

    def __init__(self, path):
        path = Path(path)
        raw = np.memmap(path, dtype=np.uint8, mode="r")
        data = memoryview(raw)
        if bytes(data[:4]) != b"RVML":
            raise ValueError(f"{path} is not a lessons file")
        version, lessons, beats, senses, motor, slots = struct.unpack_from("<IIIIII", data, 4)
        if version not in (1, 2, 3) or senses != SENSE_NUMBERS or motor != MOTOR_NUMBERS or slots != SLOTS:
            raise ValueError(f"{path}: a lessons file of another layout")
        self.path, self.lessons, self.beats = path, lessons, beats
        self.kind = np.zeros(lessons, np.uint8)
        self.language = np.ones(lessons, np.float32)
        self.gap = np.zeros((lessons, beats), np.float32)
        self.period = np.zeros((lessons, beats), np.float32)
        self.aloud = np.zeros((lessons, beats), np.bool_)
        self.sense_at = np.zeros((lessons, beats), np.int64)      # byte offsets of each beat's senses
        self.motor_at = np.zeros((lessons, beats), np.int64)
        self.heard, self.thought, self.recalled0, self.recalled1, self.facts = [], [], [], [], []
        self._raw = raw
        at = 28

        def text():
            nonlocal at
            (n,) = struct.unpack_from("<H", data, at)
            at += 2
            s = bytes(data[at:at + n]).decode("utf-8")
            at += n
            return s

        for i in range(lessons):
            self.kind[i] = data[at]
            at += 1
            if version >= 3:
                self.language[i] = data[at] / 255.0
                at += 1
            facts = []
            if version >= 2:
                count = data[at]
                at += 1
                facts = [text() for _ in range(count)]
            rows = ([], [], [], [])
            for b in range(beats):
                self.gap[i, b], self.period[i, b] = struct.unpack_from("<ff", data, at)
                self.aloud[i, b] = data[at + 8] != 0
                at += 9
                for row in rows:
                    row.append(text())
                self.sense_at[i, b] = at
                at += 2 * senses
                self.motor_at[i, b] = at
                at += slots * motor
            self.heard.append(rows[0])
            self.thought.append(rows[1])
            self.recalled0.append(rows[2])
            self.recalled1.append(rows[3])
            if version < 2:
                who = rows[2][min(1, beats - 1)]
                if who.startswith("I am ") and ", a " in who and " of " in who:
                    name, rest = who[5:].split(", a ", 1)
                    facts = [name] + rest.rstrip(".").rsplit(" of ", 1)
            self.facts.append(facts)
        if at != len(raw):
            raise ValueError(f"{path}: the lessons file's length is wrong")

    def senses(self, picks):
        """[(lesson, beat)] -> [N, SENSE_NUMBERS] float32 in -1..1."""
        out = np.empty((len(picks), SENSE_NUMBERS), np.float32)
        for i, (l, b) in enumerate(picks):
            at = self.sense_at[l, b]
            out[i] = self._raw[at:at + 2 * SENSE_NUMBERS].view("<i2") / 32767.0
        return out

    def motor(self, picks, slot):
        """[(lesson, beat)], a slot -> [N, MOTOR_NUMBERS] float32 in -1..1."""
        out = np.empty((len(picks), MOTOR_NUMBERS), np.float32)
        for i, (l, b) in enumerate(picks):
            at = self.motor_at[l, b] + slot * MOTOR_NUMBERS
            out[i] = self._raw[at:at + MOTOR_NUMBERS].view(np.int8) / 127.0
        return out

    def interest(self):
        """The beats whose thought leans on who the person is, on words heard, and on a memory
        called up (few among all beats: drawn more often than they come, as the game's trainer
        draws them)."""
        own, recalling, asked = [], [], []
        for l in range(self.lessons):
            marks = self.facts[l]
            for b in range(1, self.beats):
                thought = self.thought[l][b]
                if any(m and m in thought for m in marks):
                    own.append((l, b))
                if self.heard[l][b]:
                    asked.append((l, b))
                    if self.recalled1[l][b]:
                        recalling.append((l, b))
        return own, recalling, asked


def split_senses(x):
    """x [..., SENSE_NUMBERS] -> eye [..., 2, RINGS, EYE_INPUTS], body [..., SEGMENTS,
    BODY_INPUTS], ear [..., 2, EAR_INPUTS], nose, balance, inner."""
    at = 0
    out = {}
    for name, shape in (("eye", (2, RINGS, EYE_INPUTS)), ("body", (SEGMENTS, BODY_INPUTS)), ("ear", (2, EAR_INPUTS)), ("nose", (NOSE_INPUTS,)),
                        ("balance", (BALANCE_INPUTS,)), ("inner", (INNER_INPUTS,))):
        n = int(np.prod(shape))
        out[name] = x[..., at:at + n].reshape(*x.shape[:-1], *shape)
        at += n
    return out


class LessonTeacher:
    """Lessons made into the embodied mind's inputs and targets, in the Embodied Connectome's
    own words (its tokenizer) and concepts (its codec)."""

    def __init__(self, codec, tokens, device="cuda", corrupt=0.5, seed=7):
        self.codec, self.t, self.device, self.corrupt = codec, tokens, device, corrupt
        self.end = tokens.end
        self.cache = {}
        self.g = torch.Generator(device=device).manual_seed(seed)

    def block(self, text, length=LENGTH):
        """A sentence as `length` word pieces: its pieces, END, END fill (cut to fit)."""
        ids = (self.t.encode(text) if text else [])[:length - 1] + [self.end]
        return ids + [self.end] * (length - len(ids))

    @torch.no_grad()
    def thoughts(self, sentences):
        """For each sentence: its 24 pieces, its codes at every level and what they add up to at
        the memory's places."""
        missing = sorted({s for s in sentences if s not in self.cache})
        for at in range(0, len(missing), 512):
            part = missing[at:at + 512]
            pieces = torch.tensor([self.block(s) for s in part], dtype=torch.long, device=self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ids, total = self.codec.codes_of(pieces)
            places = shrink(total.float(), MEMORY_PLACES)
            for i, s in enumerate(part):
                self.cache[s] = (pieces[i], [level[i] for level in ids], places[i])
            if len(self.cache) > 50_000:
                self.cache.clear()
        return [self.cache[s] for s in sentences]

    @torch.no_grad()
    def batch(self, lessons, picks, slot, thinking, corrupt=True):
        """picks: (lesson, beat) pairs; thinking (beat >= 1) or driving at `slot` (beat >= 2).
        -> a dict: senses_before, senses (split), heard [N, 24], memory [N, 4, 12, latent],
        so_far (for each of the eight levels [N, 24, latent]), targets (the seven levels' codes
        and the 24 pieces), fill [N, 24], effort [N, SEGMENTS, ACTIONS], brain_motor [N, 10]."""
        dev = self.device
        n = len(picks)
        of = 0 if thinking else 1
        senses = torch.tensor(lessons.senses(picks), device=dev)
        before = torch.tensor(lessons.senses([(l, b - 1) for l, b in picks]), device=dev)
        heard = torch.tensor([self.block(lessons.heard[l][b - of]) for l, b in picks], dtype=torch.long, device=dev)
        memory = torch.zeros(n, THOUGHTS_BEFORE + RECALLED, MEMORY_PLACES, self.codec.latent, device=dev)
        memory_pieces = torch.full((n, THOUGHTS_BEFORE + RECALLED, LENGTH), self.end, dtype=torch.long, device=dev)
        wanted, where = [], []
        for i, (l, b) in enumerate(picks):
            for back in range(THOUGHTS_BEFORE):
                if b - of - 1 - back >= 0:
                    wanted.append(lessons.thought[l][b - of - 1 - back])
                    where.append((i, back))
            for r, row in enumerate((lessons.recalled0, lessons.recalled1)):
                if row[l][b - of]:
                    wanted.append(row[l][b - of])
                    where.append((i, THOUGHTS_BEFORE + r))
        for (i, place), (said, _, mem) in zip(where, self.thoughts(wanted)):
            memory[i, place] = mem
            memory_pieces[i, place] = said
        target = self.thoughts([lessons.thought[l][b - of] for l, b in picks])
        pieces = torch.stack([t[0] for t in target])
        ids = [torch.stack([t[1][level] for t in target]) for level in range(len(LEVELS))]
        given = ids
        if corrupt and self.corrupt > 0:
            # (as the game's trainer: some of the codes the later levels are shown are wrong, as
            # the mind's own will be)
            given = []
            on = torch.rand(n, 1, device=dev, generator=self.g) < self.corrupt
            for level, code in enumerate(ids):
                rate = torch.rand(n, 1, device=dev, generator=self.g) * 0.3 * (1.0 - level / len(LEVELS)) * on
                wrong = torch.rand(code.shape, device=dev, generator=self.g) < rate
                given.append(torch.where(wrong, torch.randint(0, self.codec.codes, code.shape, device=dev, generator=self.g), code))
        running = self.codec.running(given)                      # eight levels' "so far" [N, 24, latent]
        if not thinking:
            # (the thought about the beat before is in the making: its levels up to the slot's)
            running = [running[min(level, slot)] for level in range(len(running))]
        motor = torch.tensor(lessons.motor(picks, slot if not thinking else 0), device=dev)
        effort = motor[:, :SEGMENTS * ACTIONS].reshape(n, SEGMENTS, ACTIONS)
        brain_motor = motor[:, SEGMENTS * ACTIONS:].clone()
        aloud = torch.tensor(lessons.aloud[np.array([p[0] for p in picks]), np.array([p[1] for p in picks])].astype(np.float32), device=dev)
        brain_motor[:, VOICE] = aloud
        brain_motor[:, JAW] = 0.5 * aloud
        fill = torch.zeros(n, LENGTH, dtype=torch.bool, device=dev)
        is_end = pieces == self.end
        first = torch.where(is_end.any(1), is_end.float().argmax(1), torch.full((n,), LENGTH, device=dev))
        fill = torch.arange(LENGTH, device=dev)[None, :] > first[:, None]
        return {"senses_before": split_senses(before), "senses": split_senses(senses), "heard": heard, "memory": memory, "memory_pieces": memory_pieces,
                "so_far": [r.float() for r in running], "targets": ids + [pieces], "fill": fill, "effort": effort,
                "brain_motor": brain_motor, "language": float(np.mean([lessons.language[l] for l, _ in picks]))}
