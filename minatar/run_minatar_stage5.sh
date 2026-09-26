#!/usr/bin/env bash
# Stage S5: per-game lambda / alpha selection for Freeway and Space Invaders
# (the paper tunes lambda and alpha per environment; S4 carried Breakout's cells
# over). Off-GLADIUS lambda {0.01, 1.0} and CQL alpha {1, 10}, 5 seeds each, plus
# one greedy-evaluation diagnostic of the failed Freeway cell (lambda 0.1).
cd "$(dirname "$0")"
PAR=${PAR:-12}; JOBS=jobs_stage5.txt; : > $JOBS
echo "off_gladius freeway ../results/minatar_final/freeway_off_gladius_lam0.1_greedyeval 0 --train_temperature 0.1 --lr_q 3e-4 --lr_xi 3e-4 --xi_steps_per_q 10 --eval_temperature 0" >> $JOBS
for G in freeway space_invaders; do for S in 0 1 2 3 4; do
  for LAM in 0.01 1.0; do echo "off_gladius $G ../results/minatar_final/${G}_off_gladius_lam${LAM} $S --train_temperature $LAM --lr_q 3e-4 --lr_xi 3e-4 --xi_steps_per_q 10" >> $JOBS; done
  for A in 1.0 10.0; do echo "cql $G ../results/minatar_final/${G}_cql_a${A} $S --cql_alpha $A --lr 1e-3" >> $JOBS; done
done; done
echo "launching $(wc -l < $JOBS) jobs, $PAR at a time"
nl -ba $JOBS | xargs -P $PAR -L 1 bash -c 'i=$0; GPU=$(( (i-1) % 3 )) bash run_minatar_seed_lane.sh "$@" > "logs_final_$(echo "$3" | tr "/" "_")_seed$4.log" 2>&1'
echo "STAGE5_DONE"
