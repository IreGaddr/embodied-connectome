#!/bin/bash
# Automated white-paper experiment suite:
#   Stage 1 (Experiment A): NCM Polish pass on ec_human_v3 (15M tokens -> 129.1M total,
#     matching tf_hours's 133M tokens!) + full benchmark + parallel NCM speed + judge.
#   Stage 2 (Experiment B): Clean 6-row matched-15M-token biological ablation suite
#     isolating Embodiment, 3D Human Ephaptic Field, 1.45 kg Human Geometry/Cortex,
#     Living Conductance Membranes, and pure Transformer baseline.
# Fully resumable: skips any run/benchmark whose output already exists.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LESSONS=$(ls data/lessons/life_[0-9]*.rvml | tr '\n' ',' | sed 's/,$//'),$(ls "$HOME"/code/games/lostvale/external/mind-work/lessons_[0-9].rvml | tr '\n' ',' | sed 's/,$//')

# Pre-flight verification
$PY -m pytest -q tests/test_mind.py

echo "================================================================"
echo "STAGE 1: NCM Polish Pass (ec_human_v3_ncm, +15M tok -> 129M total)"
echo "================================================================"
if [ ! -f runs/ec_human_v3_ncm/final.pt ]; then
  scripts/run_until_done.sh runs/ec_human_v3_ncm $PY -m ec.train_mind \
    --name ec_human_v3_ncm \
    --from-weights ec_human_v3 \
    --codec codec \
    --micro 4 --accumulate 8 --checkpoint --compile \
    --ncm-thoughts 6 --negatives 2 --ncm-weight 1.2 --rationale-weight 0.25 --corrupt 0.25 \
    --full 0.92 --rate 1.5e-4 --weight-decay 0.1 \
    --tokens 15000000 --val-every 250 \
    --lessons "$LESSONS" --lesson-test data/lessons/life_test.rvml --lesson-share 0.125 --lesson-batch 4
fi

if [ ! -f results/ec_human_v3_ncm.json ] || ! grep -q '"creativity_breaches"' results/ec_human_v3_ncm.json; then
  $PY -m ec.bench.run --mind ec_human_v3_ncm --parts bits,tasks,lambada,creativity
fi

if [ ! -f results/speed_ec_human_v3_ncm.json ]; then
  $PY -m ec.bench.speed --mind ec_human_v3_ncm --transformer tf_hours
fi

# Note: --judge uses a slow unaccelerated Python reference fallback when flash-linear-attention
# is absent; run separately on demand instead of blocking Stage 2 ablations.

echo "================================================================"
echo "STAGE 2: Matched 15M-Token Biological Ablation Suite"
echo "================================================================"

# 2.1 Pure Transformer 219M at exact 15M tokens (~12 min)
if [ ! -f runs/tf_15m/final.pt ]; then
  scripts/run_until_done.sh runs/tf_15m $PY -m ec.train_transformer \
    --name tf_15m --size param --tokens 15000000 --val-every 250
fi
if [ ! -f results/tf_15m.json ] || ! grep -q '"lambada_nats_per_word"' results/tf_15m.json; then
  $PY -m ec.bench.run --transformer tf_15m --parts bits,tasks,lambada
fi

COMMON_ABL="--codec codec --density 2.0 --compartments 128 --hops 10 --rank 192 --cortical-rank 640 --d-attn 768 --heads 12 --entry 768 --pattern-hops 3,7 --micro 4 --accumulate 8 --checkpoint --compile --ncm-thoughts 2 --negatives 2 --ncm-weight 0.35 --rationale-weight 0.25 --full 0.92 --rate 6e-4 --weight-decay 0.1 --tokens 15000000 --val-every 250"

run_abl() {
  local name="$1"; shift
  echo "--- Ablation: $name ($*) ---"
  if [ ! -f "runs/$name/final.pt" ]; then
    # shellcheck disable=SC2086
    scripts/run_until_done.sh "runs/$name" $PY -m ec.train_mind --name "$name" $COMMON_ABL "$@"
  fi
  if [ ! -f "results/$name.json" ] || ! grep -q '"lambada_nats_per_word"' "results/$name.json"; then
    $PY -m ec.bench.run --mind "$name" --parts bits,tasks,lambada
  fi
  # Reclaim redundant optimizer/duplicate checkpoints once final.pt and benchmark JSON exist
  if [ -f "runs/$name/final.pt" ] && [ -f "results/$name.json" ]; then
    rm -f "runs/$name/mind.pt" "runs/$name/best.pt" "runs/$name/mind.tmp"
  fi
}

# 2.2 Full Human Embodied Connectome (Living + Human 3D Geometry/Cortex + 3D Ephaptic + FlyEM + MB + Ragnavoxel Body)
run_abl abl_full_15m --lessons "$LESSONS" --lesson-test data/lessons/life_test.rvml --lesson-share 0.125 --lesson-batch 4

# 2.3 Minus Ragnavoxel Body (isolates Embodiment)
run_abl abl_nobody_15m --no-body

# 2.4 Minus 3D Human Ephaptic Field (isolates 3D Ephaptic Volume Conduction vs abl_nobody_15m)
run_abl abl_nofield_15m --no-body --no-field

# 2.5 Minus 1.45 kg Human Geometry & Nerves.cpp Regional Cortical Expansion (isolates Human Encephalization vs abl_nobody_15m)
run_abl abl_flygeo_15m --no-body --fly-geometry

# 2.6 Minus Living Conductance Membranes (strictly matched Serial StaticHop vs abl_nofield_15m)
run_abl abl_static_15m --static

# Final consolidated report
$PY -m ec.report
echo "ALL PAPER EXPERIMENTS COMPLETE!"
