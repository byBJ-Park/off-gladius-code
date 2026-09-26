#!/usr/bin/env python
"""
Pick the "medium" behaviour checkpoint of one game: the evaluation checkpoint
whose greedy score is closest to `frac` (default 0.5) of the final score, the
final score being the mean of the last three evaluations to damp evaluation
noise.

Usage:
    python pick_medium.py --game breakout [--frac 0.5]
"""
import argparse
import json
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent

p = argparse.ArgumentParser()
p.add_argument("--game", required=True)
p.add_argument("--frac", type=float, default=0.5)
a = p.parse_args()
d = _HERE / "behaviour" / a.game
log = json.load(open(d / "log.json"))
scores = np.array([e["greedy_score"] for e in log]); frames = [e["frame"] for e in log]
final = scores[-3:].mean(); target = a.frac * final
i = int(np.argmin(np.abs(scores - target)))
print(f"{a.game}: final(mean of last 3)={final:.2f}  target={target:.2f}  "
      f"picked frame={frames[i]} score={scores[i]:.2f}  -> {d / f'ckpt_{frames[i]:08d}.pt'}")
print(d / f"ckpt_{frames[i]:08d}.pt")
