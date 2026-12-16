#!/bin/bash
# Verbatim memory: does a remembered thought's own pieces beside its concepts close the gap to the
# token transformer? A/B on the fast proxy (the same mind with transformer blocks for the hops),
# then the living, embodied mind with it at the hours EC-16 had, the transformer at those hours,
# the parts' ablations, benches, judge, report. Progress: logs/queue.log
cd "$(dirname "$0")/.."
PY=.venv/bin/python
Q=logs/queue.log
say() { echo "$(date '+%Y-%m-%d %H:%M') $*" >> "$Q"; }
step() { local name=$1; shift; say "START $name"; if "$@" >> "logs/$name.log" 2>&1; then say "DONE $name"; else say "FAIL $name (see logs/$name.log)"; exit 1; fi; }
train() {
  local name=$1; shift
  if [ -f "runs/$name/final.pt" ]; then return 0; fi
  say "START train $name"
  if scripts/run_until_done.sh "runs/$name" "$@" >> "logs/$name.log" 2>&1; then say "DONE train $name $(grep '^done' logs/$name.log | tail -1)"
  else say "FAIL train $name (see logs/$name.log)"; exit 1; fi
}
bench() {
  local name=$1; shift
  if [ -f "results/$name.json" ] && grep -q bench_seconds "results/$name.json"; then return 0; fi
  say "START bench $name"
  if $PY -m ec.bench.run "$@" >> "logs/bench_$name.log" 2>&1; then say "DONE bench $name"; else say "FAIL bench $name (see logs/bench_$name.log)"; exit 1; fi
}
final_val() { $PY -c "import json; print([json.loads(l) for l in open('runs/$1/log.jsonl') if 'val_nats' in l][-1]['val_nats'])"; }

# 0. the living EC's benches (running when this was started)
while pgrep -f "^\S*python\S* -m ec.bench.run --mind ec_live" > /dev/null; do sleep 60; done
grep -q bench_seconds results/ec_live.json || { say "FAIL bench ec_live (see logs/bench_ec_live.log)"; exit 1; }
say "DONE bench ec_live"

step tests $PY -m pytest -q tests

# 1. the A/B, 20 M pieces each, the spoken objective
TF="--network transformer --width 1024 --hops 16 --heads 16 --tokens 20000000"
train ncm_tfs_20m $PY -m ec.train_mind --name ncm_tfs_20m $TF --no-memory-pieces
train ncm_tfm_20m $PY -m ec.train_mind --name ncm_tfm_20m $TF
A=$(final_val ncm_tfs_20m); B=$(final_val ncm_tfm_20m)
say "A/B verbatim memory: concepts alone $A, with pieces $B nats a piece"
if $PY -c "import sys; sys.exit(0 if $B < $A else 1)"; then MEM=""; say "verbatim memory kept"; else MEM="--no-memory-pieces"; say "verbatim memory dropped"; fi

# 2. the living, embodied mind with what won, at EC-16's hours; the transformer at those hours
LESSONS=$(ls data/lessons/life_[0-9]*.rvml | tr '\n' ',' | sed 's/,$//'),$(ls $HOME/code/games/lostvale/external/mind-work/lessons_[0-9].rvml | tr '\n' ',' | sed 's/,$//')
LIVE="--density 16 --hops 6 --heads 4 --checkpoint $MEM --lessons $LESSONS --lesson-test data/lessons/life_test.rvml"
train ec_mind $PY -m ec.train_mind --name ec_mind $LIVE --hours 14.66 --snapshots 2604
bench ec_mind --mind ec_mind
[ -f runs/tf_hours/final.pt ] || train tf_hours $PY -m ec.train_transformer --name tf_hours --hours 14.66 --snapshots 1228,6212
bench tf_hours --transformer tf_hours

# 3. what each part adds, at 20 M pieces
train ec_mind_20m $PY -m ec.train_mind --name ec_mind_20m $LIVE --branch-from ec_mind --branch-step 2604 --tokens 20000000
train ec_nobody_20m $PY -m ec.train_mind --name ec_nobody_20m $LIVE --no-body --tokens 20000000
train ec_nofield_20m $PY -m ec.train_mind --name ec_nofield_20m $LIVE --no-field --tokens 20000000
train ec_static_20m $PY -m ec.train_mind --name ec_static_20m --density 16 --hops 6 --heads 4 --static $MEM --tokens 20000000
[ -f runs/tf_20m/final.pt ] || train tf_20m $PY -m ec.train_transformer --name tf_20m --branch-from tf_hours --branch-step 1228 --tokens 20000000
for m in ec_mind_20m ec_nobody_20m ec_nofield_20m ec_static_20m ncm_tfs_20m ncm_tfm_20m; do bench $m --mind $m; done
bench tf_20m --transformer tf_20m

# 4. judge and report
step judge $PY -m ec.bench.run --judge
step report $PY -m ec.report
say "ALL DONE"
