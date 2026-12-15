#!/bin/bash
# The whole remaining plan, one GPU job after another. Each job is skipped when its result is
# already there, so the queue can be started again after a stop. Progress: logs/queue.log
cd "$(dirname "$0")/.."
PY=.venv/bin/python
Q=logs/queue.log
say() { echo "$(date '+%Y-%m-%d %H:%M') $*" >> "$Q"; }

train() {   # run_dir log args...
  local name=$1; shift
  if [ -f "runs/$name/final.pt" ]; then return 0; fi
  say "START train $name"
  if scripts/run_until_done.sh "runs/$name" "$@" >> "logs/$name.log" 2>&1; then
    say "DONE train $name $(grep '^done' logs/$name.log | tail -1)"
  else
    say "FAIL train $name (see logs/$name.log)"; exit 1
  fi
}

bench() {   # name args...
  local name=$1; shift
  if [ -f "results/$name.json" ] && grep -q bench_seconds "results/$name.json"; then return 0; fi
  say "START bench $name"
  if $PY -m ec.bench.run "$@" >> "logs/bench_$name.log" 2>&1; then
    say "DONE bench $name"
  else
    say "FAIL bench $name (see logs/bench_$name.log)"; exit 1
  fi
}

bench ec16 --mind ec16
bench SmolLM2-135M --open HuggingFaceTB/SmolLM2-135M
bench SmolLM2-360M --open HuggingFaceTB/SmolLM2-360M
# the transformer at the GPU hours EC-16 took, with snapshots to branch the equal-pieces runs from
EC_HOURS=$($PY -c "import torch; print(round(torch.load('runs/ec16/final.pt', weights_only=False, map_location='cpu')['cost']['seconds'] / 3600, 3))")
train tf_hours $PY -m ec.train_transformer --name tf_hours --hours "$EC_HOURS" --snapshots 1228,6212
train tf_tokens $PY -m ec.train_transformer --name tf_tokens --branch-from tf_hours --branch-step 6212 --tokens 101142528
train tf_20m $PY -m ec.train_transformer --name tf_20m --branch-from tf_hours --branch-step 1228 --tokens 20000000
train ec16_20m $PY -m ec.train_mind --name ec16_20m --branch-from ec16 --branch-step 2604 --tokens 20000000
train ec0_20m $PY -m ec.train_mind --name ec0_20m --density 0 --tokens 20000000
train ec1_20m $PY -m ec.train_mind --name ec1_20m --density 1 --tokens 20000000
train ec4_20m $PY -m ec.train_mind --name ec4_20m --density 4 --tokens 20000000
for m in tf_hours tf_tokens tf_20m; do bench $m --transformer $m; done
for m in ec16_20m ec0_20m ec1_20m ec4_20m; do bench $m --mind $m; done
if ! grep -q '"creativity": {' results/ec16.json || ! grep -q '"creativity": {' results/ec4_20m.json; then
  say "START judge"
  $PY -m ec.bench.run --judge >> logs/bench_judge.log 2>&1 && say "DONE judge" || { say "FAIL judge (see logs/bench_judge.log)"; exit 1; }
fi
say "START report"
$PY -m ec.report >> logs/report.log 2>&1 && say "DONE report" || { say "FAIL report (see logs/report.log)"; exit 1; }
say "ALL DONE"
