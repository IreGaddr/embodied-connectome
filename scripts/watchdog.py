"""Watches every training run the queue starts and stops one that is wasting the GPU.

It reads the run the queue log last started (logs/queue.log, "START train NAME") and that run's
runs/NAME/log.jsonl, and stops the run (marks runs/NAME/ABORT with the reason, so
scripts/run_until_done.sh does not resume it, then ends its trainer) when:

  - a training loss or a held-out loss is not a finite number;
  - the held-out loss has risen at two validations running (by more than 1 % over the best);
  - the training loss has stopped falling: after the warmup, during the constant learning rate,
    the mean of the last 100 logged steps is not 1 % below the mean of the 100 logged steps
    1,000 steps before (the decay at the end is left alone: it is meant to be flat then gain);
  - nothing has been written to the log for 30 minutes while the trainer runs (a hang).

Each check and each stop is written to logs/watchdog.log; a stop also to logs/queue.log.

    python scripts/watchdog.py        (left running beside the queue)
"""
import json
import math
import os
import re
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUEUE = ROOT / "logs" / "queue.log"
LOG = ROOT / "logs" / "watchdog.log"
WINDOW = 100          # logged steps averaged (each is 10 steps)
LAG = 100             # logged steps back (1,000 steps)
HANG = 30 * 60


def say(msg, queue=False):
    line = f"{time.strftime('%Y-%m-%d %H:%M')} {msg}"
    with open(LOG, "a") as f:
        f.write(line + "\n")
    if queue:
        with open(QUEUE, "a") as f:
            f.write(line + "\n")


def current_run():
    started = done = None
    for line in QUEUE.read_text().splitlines():
        m = re.search(r"START train (\S+)", line)
        if m:
            started, done = m.group(1), None
        m = re.search(r"(DONE|FAIL) train (\S+)", line)
        if m and m.group(2) == started:
            done = started
    return None if started is None or started == done else started


def trainer_pids(name):
    out = subprocess.run(["pgrep", "-f", f"^\\S*python\\S* -m ec.train_\\w+ --name {name}( |$)"], capture_output=True, text=True).stdout
    return [int(p) for p in out.split()]


def verdict(rows):
    """The reason to stop, or None."""
    train = [r for r in rows if "nats" in r and "val_nats" not in r]
    vals = [r for r in rows if "val_nats" in r]
    for r in train[-5:] + vals[-2:]:
        x = r.get("nats", r.get("val_nats"))
        if x is None or not math.isfinite(x):
            return f"loss is not a number at step {r['step']}"
    if len(vals) >= 3:
        best = min(v["val_nats"] for v in vals[:-2])
        if vals[-1]["val_nats"] > best * 1.01 and vals[-2]["val_nats"] > best * 1.01:
            return f"held-out loss rose at two validations running ({vals[-2]['val_nats']:.3f}, {vals[-1]['val_nats']:.3f} against the best {best:.3f})"
    if len(train) >= WINDOW + LAG:
        rate = [r["lr"] for r in train]
        top = max(rate)
        now, then = train[-WINDOW:], train[-WINDOW - LAG:-LAG]
        steady = all(abs(r["lr"] - top) < 1e-9 * max(1.0, top) for r in now + then)
        if steady:
            a = sum(r["nats"] for r in now) / WINDOW
            b = sum(r["nats"] for r in then) / WINDOW
            if a > 0.99 * b:
                return f"training loss stopped falling ({b:.3f} 1,000 steps ago, {a:.3f} now)"
    return None


def main():
    say("watchdog started")
    seen = {}
    while True:
        name = current_run()
        if name:
            path = ROOT / "runs" / name / "log.jsonl"
            pids = trainer_pids(name)
            if path.exists() and pids:
                rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
                reason = verdict(rows)
                age = time.time() - path.stat().st_mtime
                if reason is None and age > HANG:
                    reason = f"no log line for {age / 60:.0f} minutes"
                last = rows[-1]["step"] if rows else 0
                if seen.get(name) != last:
                    say(f"{name}: step {last}, ok" if reason is None else f"{name}: step {last}")
                    seen[name] = last
                if reason:
                    (ROOT / "runs" / name / "ABORT").write_text(reason + "\n")
                    say(f"ABORT train {name}: {reason}", queue=True)
                    for p in pids:
                        try:
                            os.kill(p, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
        time.sleep(60)


if __name__ == "__main__":
    main()
