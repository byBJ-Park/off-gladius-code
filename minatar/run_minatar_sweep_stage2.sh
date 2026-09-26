#!/usr/bin/env bash
# Stage S3b (Breakout): Off-GLADIUS lr_q x lr_xi x xi_steps sub-grid at the lambda
# selected from stage 1 (0.1), minus the already-measured (3e-4, 3e-3, 5) cell,
# plus a CQL extension because its stage-1 optimum (alpha 5, lr 3e-4) sat on the
# grid edge: alpha {5, 10} x lr {3e-4, 1e-3} minus the measured (5, 3e-4).
cd "$(dirname "$0")"
PAR=${PAR:-12}; GAME=breakout; LAM=0.1
JOBS=jobs_sweep2_$GAME.txt; : > $JOBS
for LRQ in 1e-4 3e-4; do for LRXI in 3e-4 3e-3; do for XI in 5 10; do
  [ "$LRQ" = "3e-4" ] && [ "$LRXI" = "3e-3" ] && [ "$XI" = "5" ] && continue
  for S in 0 1 2; do
    echo "off_gladius $GAME ../results/minatar_sweep_$GAME/og_lam${LAM}_lrq${LRQ}_lrxi${LRXI}_xi${XI} $S --train_temperature $LAM --lr_q $LRQ --lr_xi $LRXI --xi_steps_per_q $XI" >> $JOBS
  done
done; done; done
for A in 5.0 10.0; do for LR in 3e-4 1e-3; do
  [ "$A" = "5.0" ] && [ "$LR" = "3e-4" ] && continue
  for S in 0 1 2; do echo "cql $GAME ../results/minatar_sweep_$GAME/cql_a${A}_lr${LR} $S --cql_alpha $A --lr $LR" >> $JOBS; done
done; done
echo "launching $(wc -l < $JOBS) jobs, $PAR at a time"
nl -ba $JOBS | xargs -P $PAR -L 1 bash -c 'i=$0; GPU=$(( (i-1) % 3 )) bash run_minatar_seed_lane.sh "$@" > "logs_sweep/$(echo "$3" | tr "/" "_")_seed$4.log" 2>&1'
echo "SWEEP2_DONE"
