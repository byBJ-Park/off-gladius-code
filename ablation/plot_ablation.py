#!/usr/bin/env python
"""
Ablation figures for Off-GLADIUS on LunarLander-v3, from results/ablation/.

Two ablations, each sharing the main run as its baseline cell:
    temperature lambda in {0.01, 0.1, 1.0}   at xi_steps_per_q = 10
    xi_steps_per_q in {1, 5, 10, 20}         at lambda = 0.1

Produces, for each ablation, a learning-curve figure in the same style as the
main per-environment figures, plus a compact final-performance figure with
error bars over the final 20% of evaluations.

Usage:
    python plot_ablation.py [--out_dir DIR]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parent
_RESULTS = _REPO_ROOT / "results"
_ABL = _RESULTS / "ablation"

THRESHOLD = 200.0
DATASET_MEAN = 13.58

# ablation dir -> (cell order, x tick labels, axis label, output stem)
ABLATIONS = {
    "temperature_lambda": (
        ["lam0.01", "lam0.1", "lam1.0"],
        ["0.01", "0.1", "1.0"],
        r"Temperature $\lambda$",
        "ablation_lambda",
    ),
    "xi_steps": (
        ["xi1", "xi5", "xi10", "xi20"],
        ["1", "5", "10", "20"],
        r"Ascent steps $K_\xi$",
        "ablation_xi",
    ),
}


def load_cell(ablation: str, cell: str):
    d = _ABL / ablation / cell
    files = sorted(glob.glob(str(d / "learning_curve_*.npz")))
    summary = d / "summary.json"
    if not files or not summary.exists():
        return None
    z = np.load(files[-1])
    s = json.loads(summary.read_text())
    return {
        "steps": z["steps"], "means": z["means"], "stds": z["stds"],
        "cell_mean": s["table1_final_reward_mean"],
        "cell_std": s["table1_final_reward_std"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default=str(_RESULTS))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for ablation, (cells, labels, axis_label, stem) in ABLATIONS.items():
        loaded = [(lab, load_cell(ablation, c)) for lab, c in zip(labels, cells)]
        missing = [lab for lab, d in loaded if d is None]
        if missing:
            print(f"[skip] {ablation}: missing cells {missing}")
            continue

        # Ordered sweep, so a sequential colormap reads better than categorical;
        # the best-performing cell is pulled out in red.
        colors = list(plt.cm.viridis(np.linspace(0.15, 0.85, len(loaded))))
        best = int(np.argmax([d["cell_mean"] for _, d in loaded]))
        colors[best] = matplotlib.colors.to_rgba("tab:red")

        # ── learning curves ──────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for i, ((lab, d), color) in enumerate(zip(loaded, colors)):
            ax.plot(d["steps"], d["means"], color=color,
                    linewidth=2.6 if i == best else 1.8, label=lab,
                    zorder=3 if i == best else 2)
            ax.fill_between(d["steps"], d["means"] - d["stds"], d["means"] + d["stds"],
                            color=color, alpha=0.18 if i == best else 0.12,
                            zorder=3 if i == best else 2)
        ax.axhline(DATASET_MEAN, color="tab:green", linestyle="--", linewidth=1.5,
                   label=f"Dataset Mean Return ({DATASET_MEAN:.0f})")
        ax.axhline(THRESHOLD, color="tab:orange", linestyle="--", linewidth=1.5,
                   label=f"Solved Threshold ({THRESHOLD:.0f})")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Average Episode Return")
        ax.legend(loc="lower right", fontsize=8, title=axis_label, title_fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"{stem}_curves.png", dpi=200, bbox_inches="tight")
        fig.savefig(out_dir / f"{stem}_curves.pdf", bbox_inches="tight")
        plt.close(fig)

        # ── final performance with error bars ────────────────────────────
        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        xs = np.arange(len(loaded))
        means = np.array([d["cell_mean"] for _, d in loaded])
        stds = np.array([d["cell_std"] for _, d in loaded])
        ax.errorbar(xs, means, yerr=stds, marker="o", markersize=7, linewidth=2,
                    capsize=5, color="0.45", ecolor="0.45", zorder=2)
        ax.errorbar(xs[best], means[best], yerr=stds[best], marker="o", markersize=10,
                    capsize=6, color="tab:red", ecolor="tab:red", linewidth=2, zorder=3)
        ax.axhline(DATASET_MEAN, color="tab:green", linestyle="--", linewidth=1.5,
                   label=f"Dataset Mean Return ({DATASET_MEAN:.0f})")
        ax.axhline(THRESHOLD, color="tab:orange", linestyle="--", linewidth=1.5,
                   label=f"Solved Threshold ({THRESHOLD:.0f})")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_xlabel(axis_label)
        ax.set_ylabel("Average Episode Return")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"{stem}_final.png", dpi=200, bbox_inches="tight")
        fig.savefig(out_dir / f"{stem}_final.pdf", bbox_inches="tight")
        plt.close(fig)

        print(f"Saved -> {out_dir / (stem + '_curves.png')}  (+ .pdf)")
        print(f"Saved -> {out_dir / (stem + '_final.png')}  (+ .pdf)")
        for lab, d in loaded:
            print(f"    {axis_label} = {lab:>5}: {d['cell_mean']:7.2f} ± {d['cell_std']:.2f}")


if __name__ == "__main__":
    main()
