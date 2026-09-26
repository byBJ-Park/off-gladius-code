#!/usr/bin/env python
"""Merge per-seed runs (OUTDIR/seed*/learning_curve_*.npz) into one Table-1 cell.

Usage: python aggregate_seeds.py OUTDIR [--window 0.2]
Writes OUTDIR/summary.json and OUTDIR/learning_curve_merged.npz in the shape the
multi-seed drivers produce, so plotting and collection scripts can read them.
"""
import argparse, json
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("--window", type=float, default=0.2)
a = ap.parse_args()
root = Path(a.outdir)
curves, seeds, steps = [], [], None
for d in sorted(root.glob("seed*")):
    f = sorted(d.glob("learning_curve_*.npz"))
    if not f:
        print(f"  {d.name}: no curve yet"); continue
    z = np.load(f[-1])
    curves.append(z["all_curves"][0]); seeds.append(int(z["seeds"][0]))
    steps = z["steps"] if steps is None else steps
m = np.stack(curves)
w0 = max(0, int(m.shape[1] * (1 - a.window)))
per_seed = m[:, w0:].mean(axis=1)
cfg_files = sorted(root.glob("seed*/summary.json"))
cfg = json.load(open(cfg_files[0])) if cfg_files else {}
out = {"seeds": seeds, "n_seeds": len(seeds),
       "table1_final_reward_mean": float(per_seed.mean()),
       "table1_final_reward_std": float(per_seed.std()),
       "table1_per_seed": per_seed.round(2).tolist(),
       "final_mean_reward": float(m[:, -1].mean()), "final_std_reward": float(m[:, -1].std()),
       "table1_window_frac": a.window,
       "config": {k: v for k, v in cfg.items() if k not in ("seeds", "table1_final_reward_mean", "table1_final_reward_std")}}
np.savez(root / "learning_curve_merged.npz", steps=steps, means=m.mean(0), stds=m.std(0), all_curves=m, seeds=np.array(seeds))
(root / "summary.json").write_text(json.dumps(out, indent=2))
print(f"  Table-1 cell: {out['table1_final_reward_mean']:.2f} +/- {out['table1_final_reward_std']:.2f}  (n={len(seeds)} seeds)  per-seed {out['table1_per_seed']}")
