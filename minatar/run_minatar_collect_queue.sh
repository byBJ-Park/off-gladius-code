#!/usr/bin/env bash
# Stage S2: for each game, wait for its DQN to finish, pick the medium checkpoint
# and collect the 1M-transition mixed dataset.
cd "$(dirname "$0")"
PY="python -u"
for G in breakout freeway space_invaders; do
  until grep -q "DQN_DONE" behaviour_$G.log 2>/dev/null; do sleep 120; done
  CKPT=$($PY pick_medium.py --game $G | tail -1)
  echo "[$G] medium checkpoint: $CKPT"
  CUDA_VISIBLE_DEVICES=1 $PY minatar_dataCollector.py --game $G --ckpt "$CKPT" 2>&1 | grep -vE "Warning|warn"
  echo "COLLECT_DONE_$G"
done
echo "ALL_COLLECT_DONE"
