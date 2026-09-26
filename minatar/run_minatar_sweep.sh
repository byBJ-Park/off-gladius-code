#!/usr/bin/env bash
# Stage S3: Breakout screening sweep, 3 seeds per cell, jobs = one seed of one
# cell, run PAR at a time with GPUs assigned round-robin. Waits for the Breakout
# dataset first. Off-GLADIUS: lambda axis (3 cells) at lr_q 3e-4 / lr_xi 3e-3 /
# xi_steps 5, then a 2x2x2 lr_q x lr_xi x xi_steps sub-grid at every lambda is
# NOT run here; the sub-grid is launched by run_minatar_sweep_stage2.sh once the
# best lambda is known. CQL: alpha {0.1,1,5} x lr {1e-4,3e-4}.
cd "$(dirname "$0")"
PAR=${PAR:-12}
GAME=breakout
until grep -q "COLLECT_DONE_$GAME" collect_queue.log 2>/dev/null; do sleep 120; done
JOBS=jobs_sweep_$GAME.txt; : > $JOBS
for LAM in 0.01 0.1 1.0; do for S in 0 1 2; do
  echo "off_gladius $GAME ../results/minatar_sweep_$GAME/og_lam${LAM}_lrq3e-4_lrxi3e-3_xi5 $S --train_temperature $LAM --lr_q 3e-4 --lr_xi 3e-3 --xi_steps_per_q 5" >> $JOBS
done; done
for A in 0.1 1.0 5.0; do for LR in 1e-4 3e-4; do for S in 0 1 2; do
  echo "cql $GAME ../results/minatar_sweep_$GAME/cql_a${A}_lr${LR} $S --cql_alpha $A --lr $LR" >> $JOBS
done; done; done
echo "launching $(wc -l < $JOBS) jobs, $PAR at a time"
nl -ba $JOBS | xargs -P $PAR -L 1 bash -c 'i=$0; GPU=$(( (i-1) % 3 )) bash run_minatar_seed_lane.sh "$@" > "logs_sweep/$(echo "$3" | tr "/" "_")_seed$4.log" 2>&1'
echo "SWEEP1_DONE"
