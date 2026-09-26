#!/usr/bin/env python
"""
Standalone OptiDICE (closed-form, Lee et al. 2021) learning-curve plot,
3-panel (CartPole-v1 / Acrobot-v1 / LunarLander-v3), 5 seeds each.

Usage:
    python plot_optidice.py [--out_path FILE]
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

ENVS = [
    ("CartPole-v1", "cartpole", 475.0),
    ("Acrobot-v1", "acrobot", -100.0),
    ("LunarLander-v3", "lunarlander", 200.0),
]


def _latest_npz(run_dir: Path):
    files = sorted(glob.glob(str(run_dir / "learning_curve_*.npz")))
    if not files:
        return None
    d = np.load(files[-1])
    return {"steps": d["steps"], "means": d["means"], "stds": d["stds"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_path", type=str, default=str(_RESULTS / "optidice_combined.png"))
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (env_name, env_key, threshold) in zip(axes, ENVS):
        run_dir = _RESULTS / f"{env_key}_optidice_run"
        curve = _latest_npz(run_dir)
        summary_path = run_dir / "summary.json"
        dataset_mean = json.load(summary_path.open())["dataset_mean_return"] if summary_path.exists() else None

        if curve is None:
            print(f"[skip] {env_name}: no OptiDICE data found")
            ax.set_title(f"{env_name} (no data)")
            continue

        color = "tab:purple"
        ax.plot(curve["steps"], curve["means"], color=color, label="OptiDICE (n=5)", linewidth=2)
        ax.fill_between(curve["steps"], curve["means"] - curve["stds"], curve["means"] + curve["stds"], color=color, alpha=0.2)
        if dataset_mean is not None:
            ax.axhline(dataset_mean, color="tab:green", linestyle="--", linewidth=1.5, label=f"Dataset Mean Return ({dataset_mean:.0f})")
        ax.axhline(threshold, color="tab:orange", linestyle="--", linewidth=1.5, label=f"Solved Threshold ({threshold:.0f})")

        ax.set_xlabel("Ascent-Descent Iteration")
        ax.set_ylabel("Average Episode Return")
        ax.set_title(env_name)
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(True, alpha=0.3)
        print(f"[ok] {env_name}: final={curve['means'][-1]:.2f} +/- {curve['stds'][-1]:.2f}")

    fig.suptitle("OptiDICE (closed-form, Lee et al. 2021) — 5 seeds", y=1.02)
    fig.tight_layout()
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
