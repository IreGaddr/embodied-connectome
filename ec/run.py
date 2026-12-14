"""What every training run shares: the corpus's batches, a learning-rate schedule, the cost kept
(GPU time, energy drawn from the card's own power meter, executed floating-point operations,
pieces taught), logs and checkpoints that a run picks up from."""
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch

from . import data

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


class PowerMeter:
    """The card's power draw sampled every second (nvidia-smi), integrated into energy."""

    def __init__(self, every=1.0):
        self.every, self.joules, self._stop = every, 0.0, threading.Event()
        self._last = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _read(self):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
            return float(out.strip().splitlines()[0])
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None

    def _run(self):
        while not self._stop.is_set():
            w, now = self._read(), time.time()
            if w is not None:
                if self._last is not None:
                    self.joules += 0.5 * (w + self._last[1]) * (now - self._last[0])
                self._last = (now, w)
            self._stop.wait(self.every)

    def stop(self):
        self._stop.set()


class Schedule:
    """Warm up, hold, then decay to a tenth over the last `decay` share (warmup-stable-decay)."""

    def __init__(self, peak, total, warmup, decay=0.2, floor=0.1):
        self.peak, self.total, self.warmup, self.decay, self.floor = peak, total, warmup, decay, floor

    def __call__(self, step):
        if step < self.warmup:
            return self.peak * (step + 1) / self.warmup
        start = self.total * (1.0 - self.decay)
        if step < start:
            return self.peak
        f = min(1.0, (step - start) / max(1.0, self.total - start))
        return self.peak * (self.floor + (1.0 - self.floor) * 0.5 * (1.0 + np.cos(np.pi * f)))


class Batches:
    """Stretches of `length` pieces from random thought boundaries of a split's aligned stream
    (seeded, resumable)."""

    def __init__(self, split, length, seed):
        self.stream = data.aligned(split)
        self.length = length
        self.rng = np.random.default_rng(seed)

    def take(self, n):
        at = self.rng.integers(0, (len(self.stream) - self.length - 1) // data.THOUGHT, size=n) * data.THOUGHT
        return torch.from_numpy(np.stack([self.stream[a:a + self.length] for a in at]).astype(np.int64))

    def state(self):
        return self.rng.bit_generator.state

    def restore(self, s):
        self.rng.bit_generator.state = s


def fixed_windows(split, length, count, seed=7):
    """`count` non-overlapping windows of `length` pieces (from thought boundaries: `length` a
    multiple of 24) spread over a split's aligned stream (the same every time)."""
    stream = data.aligned(split)
    n = len(stream) // length
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(n, size=min(count, n), replace=False))
    return torch.from_numpy(np.stack([stream[i * length:(i + 1) * length] for i in pick]).astype(np.int64))


class Log:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, **row):
        row["time"] = time.time()
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items() if k != "time"), flush=True)


class Cost:
    """What a run has spent so far (kept across resumes)."""

    def __init__(self, state=None):
        s = state or {}
        self.seconds = s.get("seconds", 0.0)
        self.joules = s.get("joules", 0.0)
        self.flops = s.get("flops", 0.0)
        self.tokens = s.get("tokens", 0)
        self.steps = s.get("steps", 0)

    def state(self):
        return {"seconds": self.seconds, "joules": self.joules, "flops": self.flops, "tokens": self.tokens, "steps": self.steps}

    def summary(self):
        return {"gpu_hours": self.seconds / 3600.0, "energy_kwh": self.joules / 3.6e6, "pflops": self.flops / 1e15,
                "tokens": self.tokens, "steps": self.steps}


def measure_flops(fn):
    """Executed floating-point operations of one call (forward and backward if fn does both)."""
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        fn()
    return float(fc.get_total_flops())


def save(path, **state):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def gpu_free():
    """No other process is computing on the card (graphics processes of the desktop aside)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    pids = [p.strip() for p in out.splitlines() if p.strip() and p.strip() != str(os.getpid())]
    return not pids, pids
