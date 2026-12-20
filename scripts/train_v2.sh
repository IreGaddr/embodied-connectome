#!/bin/bash
# Embodied Connectome v2 training and benchmark pipeline:
#   1. Verify unit tests (including zero-leakage and membrane health checks).
#   2. Train or verify the 8-level NCM multiscale residual VQ-VAE codec (arXiv:2610.14162).
#   3. Train the Living Embodied Connectome (FlyEM synapses + living membranes + ephaptic
#      field + biological Mushroom Body + block-causal NCM + headless Ragnavoxel lives).
#   4. Benchmark head-to-head against the regular Transformer at matched tokens & GPU hours.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LESSONS=$(ls data/lessons/life_[0-9]*.rvml | tr '\n' ',' | sed 's/,$//'),$(ls "$HOME"/code/games/lostvale/external/mind-work/lessons_[0-9].rvml | tr '\n' ',' | sed 's/,$//')

# 1. Unit tests
$PY -m pytest -q tests

# 2. Ensure full 1.45 kg human 3D geometry and upgraded 8-level NCM codec exist
if [ ! -f data/plan/human_geometry.npz ]; then
  $PY -m ec.geometry build-human
fi
if [ ! -f runs/codec/codec.pt ]; then
  $PY -m ec.train_codec --name codec --minutes 15 --steps 6000
fi

# 3. Train Living Human-Scaled Embodied Connectome using WSD target-loss mode + torch.compile
#    Default: hold stable LR until val_nats <= 3.60 (beats tf_hours's 3.622) or 8-eval plateau,
#    save pre-cooldown stable.pt, then run cosine cooldown. Pass any extra flags to override.
NAME="${1:-ec_human_v3}"
shift || true
EXTRA="${*:-"--target-nats 3.60 --patience 8 --cooldown-frac 0.12"}"
# shellcheck disable=SC2086
scripts/run_until_done.sh "runs/$NAME" $PY -m ec.train_mind \
  --name "$NAME" \
  --codec codec \
  --density 2.0 --compartments 128 \
  --hops 10 --rank 192 --cortical-rank 640 --d-attn 768 --heads 12 --entry 768 \
  --pattern-hops 3,7 \
  --micro 4 --accumulate 8 --checkpoint --compile \
  --ncm-thoughts 2 --negatives 2 --ncm-weight 0.35 --rationale-weight 0.25 \
  --full 0.92 --rate 6e-4 --weight-decay 0.1 \
  --lessons "$LESSONS" --lesson-test data/lessons/life_test.rvml --lesson-share 0.125 --lesson-batch 4 \
  $EXTRA

# 4. Benchmark and generate report
$PY -m ec.bench.run --mind "$NAME"
$PY -m ec.report
