#!/usr/bin/env python
"""
Standalone BRM-FPI (Antos et al. 2008) learning-curve plot, 3-panel
(CartPole-v1 / Acrobot-v1 / LunarLander-v3), combining each env's 5-seed
base run with its 2-seed extra run (7 seeds total).

Usage:
    python plot_brm_fpi.py [--out_path FILE]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from combine_figure import _brm_fpi_curve, _REPO_ROOT

ENVS = [
    ("CartPole-v1", "CartPolev1", 475.0, 66.90),
    ("Acrobot-v1", "Acrobotv1", -100.0, None),
    ("LunarLander-v3", "LunarLanderv3", 200.0, None),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_path", type=str, default=str(_REPO_ROOT / "results" / "brm_fpi_combined.png"))
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (env_name, env_key, threshold, _) in zip(axes, ENVS):
        curve = _brm_fpi_curve(env_key)
        if curve is None:
            print(f"[skip] {env_name}: no BRM-FPI data found")
            ax.set_title(f"{env_name} (no data)")
            continue

        color = "tab:brown"
        ax.plot(curve["steps"], curve["means"], color=color, label="BRM-FPI (n=5)", linewidth=2)
        ax.fill_between(
            curve["steps"], curve["means"] - curve["stds"], curve["means"] + curve["stds"],
            color=color, alpha=0.2,
        )
        ax.axhline(threshold, color="tab:orange", linestyle="--", linewidth=1.5, label=f"Solved Threshold ({threshold:.0f})")

        ax.set_xlabel("Outer-Round Q-Step")
        ax.set_ylabel("Average Episode Return")
        ax.set_title(env_name)
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(True, alpha=0.3)
        print(f"[ok] {env_name}: {len(curve['steps'])} eval points, final={curve['means'][-1]:.2f} +/- {curve['stds'][-1]:.2f}")

    fig.suptitle("BRM-FPI (Antos et al. 2008) — 5 seeds", y=1.02)
    fig.tight_layout()
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
