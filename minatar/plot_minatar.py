#!/usr/bin/env python
"""Learning curves for one MinAtar game: Off-GLADIUS vs CQL (+ optional extra cells).

Usage:
    python plot_minatar.py --game breakout --og DIR --cql DIR [--extra LABEL::DIR ...] [--out PNG]
Each DIR holds learning_curve_merged.npz (from aggregate_seeds.py) or learning_curve_*.npz.
"""
import argparse, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
REF = {  # dataset mean return, medium-policy greedy score (from the .setup.txt files)
    "breakout": (4.983, 9.350), "freeway": (18.302, 29.600), "space_invaders": (14.833, 27.350),
}

def load(d):
    f = sorted(glob.glob(str(Path(d) / "learning_curve_merged.npz"))) or sorted(glob.glob(str(Path(d) / "learning_curve_*.npz")))
    z = np.load(f[-1]); m = z["all_curves"]
    return z["steps"], m.mean(0), m.std(0), m.shape[0]

ap = argparse.ArgumentParser()
ap.add_argument("--game", required=True)
ap.add_argument("--og", required=True); ap.add_argument("--cql", required=True)
ap.add_argument("--extra", nargs="*", default=[])
ap.add_argument("--out", default=None)
a = ap.parse_args()
fig, ax = plt.subplots(figsize=(7.0, 5.0))
series = [("Off-GLADIUS", "tab:red", a.og), ("CQL", "tab:blue", a.cql)]
series += [(e.split("::", 1)[0], c, e.split("::", 1)[1]) for e, c in zip(a.extra, ["tab:purple", "tab:brown", "tab:olive", "tab:gray"])]
for lab, col, d in series:
    steps, m, s, n = load(d)
    ours = lab == "Off-GLADIUS"
    ax.plot(steps, m, color=col, label=f"{lab} (n={n})", linewidth=3.2 if ours else 1.8, zorder=10 if ours else 3)
    ax.fill_between(steps, m - s, m + s, color=col, alpha=0.22 if ours else 0.12, zorder=9 if ours else 2)
dmean, medium = REF[a.game]
ax.axhline(dmean, color="tab:green", linestyle="--", linewidth=1.5, label=f"Dataset Mean Return ({dmean:.1f})")
ax.axhline(medium, color="tab:orange", linestyle="--", linewidth=1.5, label=f"Behaviour policy ({medium:.1f})")
ax.set_xlabel("Iteration", fontsize=20); ax.set_ylabel("Average Episode Return", fontsize=20)
ax.tick_params(axis="both", labelsize=16); ax.set_title(f"MinAtar {a.game}", fontsize=16)
ax.legend(loc="lower right", fontsize=9); fig.tight_layout()
out = Path(a.out or (_HERE.parent / "results" / f"minatar_{a.game}.png"))
fig.savefig(out, dpi=200, bbox_inches="tight"); fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
print("Saved ->", out)
