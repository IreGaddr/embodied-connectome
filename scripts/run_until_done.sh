#!/bin/bash
# Runs a trainer until its run has its final weights (it resumes from its checkpoint after a
# stop), at most five tries; never again once the watchdog has stopped it (RUN_DIR/ABORT).
# Usage: ./scripts/run_until_done.sh RUN_DIR python -m ec.train_mind ...
dir=$1; shift
for try in 1 2 3 4 5; do
  [ -f "$dir/ABORT" ] && { echo "stopped by the watchdog: $(cat "$dir/ABORT")" >&2; exit 1; }
  "$@" && [ -f "$dir/final.pt" ] && exit 0
  [ -f "$dir/final.pt" ] && exit 0
  [ -f "$dir/ABORT" ] && { echo "stopped by the watchdog: $(cat "$dir/ABORT")" >&2; exit 1; }
  echo "try $try stopped; resuming in 30 s" >&2
  sleep 30
done
exit 1
