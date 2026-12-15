#!/bin/bash
# The living, embodied Embodied Connectome, from the field's geometry to the report: each step
# starts when the one before is done (one heavy job at a time). Progress: logs/queue.log
cd "$(dirname "$0")/.."
PY=.venv/bin/python
Q=logs/queue.log
RVMIND=$HOME/code/games/lostvale/build/release/ragnavoxel/rvmind
say() { echo "$(date '+%Y-%m-%d %H:%M') $*" >> "$Q"; }
step() {   # name command...
  local name=$1; shift
  say "START $name"
  if "$@" >> "logs/$name.log" 2>&1; then say "DONE $name"; else say "FAIL $name (see logs/$name.log)"; exit 1; fi
}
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
bench() {
  local name=$1; shift
  if [ -f "results/$name.json" ] && grep -q bench_seconds "results/$name.json"; then return 0; fi
  say "START bench $name"
  if $PY -m ec.bench.run "$@" >> "logs/bench_$name.log" 2>&1; then say "DONE bench $name"; else say "FAIL bench $name (see logs/bench_$name.log)"; exit 1; fi
}

# 1. the diagnosis runs on the GPU first
until grep -q "DIAGNOSIS DONE" "$Q" || grep -q "FAIL train ec16_20m\|FAIL train ncm_tf_20m" "$Q"; do sleep 60; done

# 2. the field between kinds, from where their synapses are
[ -f data/plan/geometry.npz ] || step geometry $PY -m ec.geometry build

# 3. what the mind must hold to
step tests $PY -m pytest -q tests

# 4. lives lived in headless Ragnavoxel (rvmind, 6 threads)
gen() {
  mkdir -p data/lessons
  for i in $(seq 0 19); do
    [ -f data/lessons/life_$i.rvml ] || (cd "$HOME/code/games/lostvale" && "$RVMIND" lessons --out "$OLDPWD/data/lessons/life_$i.rvml.part" --count 5000 --seed $((1000 + i)) --beats 7 --threads 6) && mv data/lessons/life_$i.rvml.part data/lessons/life_$i.rvml || return 1
  done
  [ -f data/lessons/life_test.rvml ] || (cd "$HOME/code/games/lostvale" && "$RVMIND" lessons --out "$OLDPWD/data/lessons/life_test.rvml.part" --count 1000 --seed 777 --beats 7 --threads 6) && mv data/lessons/life_test.rvml.part data/lessons/life_test.rvml
}
step lessons gen
LESSONS=$(ls data/lessons/life_[0-9]*.rvml | tr '\n' ',' | sed 's/,$//'),$(ls $HOME/code/games/lostvale/external/mind-work/lessons_[0-9].rvml | tr '\n' ',' | sed 's/,$//')
LIVE="--density 16 --hops 6 --heads 4 --checkpoint --lessons $LESSONS --lesson-test data/lessons/life_test.rvml"

# 5. the living, embodied mind: the hours EC-16 had (14.66 GPU-h), the transformer at those hours
train ec_live $PY -m ec.train_mind --name ec_live $LIVE --hours 14.66 --snapshots 2604
bench ec_live --mind ec_live
if [ ! -f runs/tf_hours/final.pt ]; then
  train tf_hours $PY -m ec.train_transformer --name tf_hours --hours 14.66 --snapshots 1228,6212
fi
bench tf_hours --transformer tf_hours

# 6. what each part adds, at 20 M pieces: the living mind; without its body; without its field;
#    without the membrane; with standard transformer blocks for the hops
train ec_live_20m $PY -m ec.train_mind --name ec_live_20m $LIVE --branch-from ec_live --branch-step 2604 --tokens 20000000
train ec_nobody_20m $PY -m ec.train_mind --name ec_nobody_20m $LIVE --no-body --tokens 20000000
train ec_nofield_20m $PY -m ec.train_mind --name ec_nofield_20m $LIVE --no-field --tokens 20000000
train ec_static_20m $PY -m ec.train_mind --name ec_static_20m --density 16 --hops 6 --heads 4 --static --tokens 20000000
train ncm_tfs_20m $PY -m ec.train_mind --name ncm_tfs_20m --network transformer --width 1024 --hops 16 --heads 16 --tokens 20000000
for m in ec_live_20m ec_nobody_20m ec_nofield_20m ec_static_20m ncm_tfs_20m ec16_20m ncm_tf_20m; do bench $m --mind $m; done

# 7. judge and report
step judge $PY -m ec.bench.run --judge
step report $PY -m ec.report
say "LIVING DONE"
