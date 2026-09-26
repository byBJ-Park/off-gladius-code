#!/usr/bin/env bash
# One seed of one MinAtar cell, for parallel seeds merged by ../aggregate_seeds.py.
# Usage: GPU=g run_minatar_seed_lane.sh {off_gladius|cql} GAME OUTDIR SEED [extra flags...]
cd "$(dirname "$0")"
METHOD=$1; GAME=$2; OUT=$3; SEED=$4; shift 4
echo "##### MinAtar ${METHOD} ${GAME}  seed=${SEED}  $* #####"
CUDA_VISIBLE_DEVICES=${GPU:-0} python -u ${METHOD}_minatar.py \
  --game "$GAME" --seeds "$SEED" "$@" --output_dir "${OUT}/seed${SEED}"
echo "STREAM_DONE_seed${SEED}"
