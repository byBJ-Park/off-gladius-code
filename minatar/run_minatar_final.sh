#!/usr/bin/env bash
# Stage S4: selected Breakout cells on all three games, 5 seeds, plus BC.
#   Off-GLADIUS: lambda 0.1, lr_q 3e-4, lr_xi 3e-4, xi_steps 10   (10.39 on Breakout)
#   CQL:         alpha 5.0, lr 1e-3                               ( 8.43 on Breakout)
cd "$(dirname "$0")"
PAR=${PAR:-12}; JOBS=jobs_final.txt; : > $JOBS
for G in breakout freeway space_invaders; do for S in 0 1 2 3 4; do
  echo "off_gladius $G ../results/minatar_final/${G}_off_gladius $S --train_temperature 0.1 --lr_q 3e-4 --lr_xi 3e-4 --xi_steps_per_q 10" >> $JOBS
  echo "cql $G ../results/minatar_final/${G}_cql $S --cql_alpha 5.0 --lr 1e-3" >> $JOBS
done; done
echo "launching $(wc -l < $JOBS) jobs, $PAR at a time"
nl -ba $JOBS | xargs -P $PAR -L 1 bash -c 'i=$0; GPU=$(( (i-1) % 3 )) bash run_minatar_seed_lane.sh "$@" > "logs_final_$(echo "$3" | tr "/" "_")_seed$4.log" 2>&1'
for G in breakout freeway space_invaders; do
  CUDA_VISIBLE_DEVICES=1 python -u bc_minatar.py --game $G --seeds 0 1 2 3 4 --output_dir ../results/minatar_final/${G}_bc 2>&1 | grep -vE "Warning|warn" > logs_final_bc_$G.log
done
echo "FINAL_DONE"
