#!/usr/bin/env bash
# Off-GLADIUS learning-rate grid on tabular FrozenLake, at K_xi = 1 (the best
# cell of the ascent-step sweep). Same grid the paper searches for the deep
# runs: lr_q in {1e-5, 3e-5, 3e-4}, lr_xi in {1e-4, 3e-4, 3e-3}.
cd "$(dirname "$0")"
for LRQ in 1e-5 3e-5 3e-4; do
  for LRX in 1e-4 3e-4 3e-3; do
    echo "##### Off-GLADIUS  lr_q=${LRQ}  lr_xi=${LRX}  K_xi=1 #####"
    OMP_NUM_THREADS=4 python run_frozenlake.py \
      --algos off_gladius --seeds 0 1 2 3 4 --train_steps 30000 --n_episodes 20000 \
      --dual_steps_per_q 1 --lr_q "$LRQ" --lr_dual "$LRX" \
      --output_dir "results_lrgrid/q${LRQ}_xi${LRX}"
  done
done
echo STREAM_DONE_FLLR
