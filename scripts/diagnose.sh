#!/bin/bash
# The diagnosis: the same thought-code mind with standard transformer blocks for the connectome's
# hops, and EC-16 itself, both to 20 M pieces. Progress: logs/queue.log
cd "$(dirname "$0")/.."
PY=.venv/bin/python
Q=logs/queue.log
say() { echo "$(date '+%Y-%m-%d %H:%M') $*" >> "$Q"; }
train() {
  local name=$1; shift
  if [ -f "runs/$name/final.pt" ]; then return 0; fi
  say "START train $name"
  if scripts/run_until_done.sh "runs/$name" "$@" >> "logs/$name.log" 2>&1; then
    say "DONE train $name $(grep '^done' logs/$name.log | tail -1)"
  else
    say "FAIL train $name (see logs/$name.log)"; exit 1
  fi
}
train ncm_tf_20m $PY -m ec.train_mind --name ncm_tf_20m --network transformer --width 1024 --hops 16 --heads 16 --tokens 20000000
train ec16_20m $PY -m ec.train_mind --name ec16_20m --branch-from ec16 --branch-step 2604 --tokens 20000000
say "DIAGNOSIS DONE"
