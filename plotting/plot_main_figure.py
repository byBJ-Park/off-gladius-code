#!/usr/bin/env python
"""
Main figures: Off-GLADIUS / CQL / OptiDICE / BRM-FPI / SBEED learning curves, one file
per environment (main_cartpole, main_acrobot, main_lunarlander), with the
dataset mean return and the solved threshold drawn as horizontal references.

Every curve is the mean over 5 seeds with a +/-1 std band, plotted against the
primal (Q / nu) update count each run recorded — not the total number of
gradient updates. Off-GLADIUS and BRM-FPI issue extra dual-ascent updates per
iteration; that cost is reported separately in the wall-clock table rather than
folded into this axis.

Usage:
    python plot_main_figure.py [--out_dir DIR] [--optidice_lunarlander DIR]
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

# (display name, env key, output stem, solved threshold, dataset mean return)
ENVS = [
    ("CartPole-v1", "cartpole", "main_cartpole", 475.0, 66.90),
    ("Acrobot-v1", "acrobot", "main_acrobot", -100.0, -240.06),
    ("LunarLander-v3", "lunarlander", "main_lunarlander", 200.0, 13.58),
]

# Colors follow the original Figure 1: Off-GLADIUS red, CQL blue, OptiDICE
# purple; BRM-FPI takes brown and SBEED olive.
METHODS = [
    ("Off-GLADIUS", "tab:red", {
        "cartpole": "cartpole_off_gladius_run",
        "acrobot": "acrobot_off_gladius_run",
        "lunarlander": "lunarlander_off_gladius_run",
    }),
    ("CQL", "tab:blue", {
        "cartpole": "cartpole_cql_run",
        "acrobot": "acrobot_cql_alpha5.0_tuf100",
        "lunarlander": "lunarlander_cql_run",
    }),
    ("OptiDICE", "tab:purple", {
        "cartpole": "cartpole_optidice_run",
        # Best-performing cell of the Acrobot learning-rate grid that keeps
        # lr_nu at the value reported for the other environments.
        "acrobot": "odgrid_acrobot/nu3e-4_phi1e-4",
        # Best cell of the LunarLander learning-rate grid (lr_nu 3e-4, lr_phi 3e-4).
        "lunarlander": "lunarlander_optidice_nu3e-04_phi3e-04_5seed",
    }),
    ("BRM-FPI", "tab:brown", {
        "cartpole": "cartpole_brm_fpi_run",
        "acrobot": "acrobot_brm_fpi_run",
        "lunarlander": "lunarlander_brm_fpi_run",
    }),
    # SBEED with one rho step per (V, pi) step, as in Algorithm 2 of Dai et al.
    # (2018); cells chosen from the rho_steps=1 lambda axis and lr grids.
    ("SBEED", "tab:olive", {
        "cartpole": "sbeed_cartpole_lam_rho1/lam0.1",
        "acrobot": "sbeed_acro_lrgrid_rho1/lam0.01_v3e-5_rho3e-3",
        "lunarlander": "sbeed_lunarlander_lrgrid_rho1/lam0.01_v3e-4_rho3e-4",
    }),
]

FINAL_WINDOW_FRAC = 0.2
# "Iteration", not "Update Step": the number of gradient updates per iteration
# differs by method (CQL 1, OptiDICE 2, Off-GLADIUS and BRM-FPI 6 or 11), so a
# name in terms of updates would not mean the same thing across curves.
XLABEL = "Iteration"


def load_curve(run_dir: Path):
    files = sorted(glob.glob(str(run_dir / "learning_curve_*.npz")))
    if not files:
        return None
    z = np.load(files[-1])
    out = {"steps": z["steps"], "means": z["means"], "stds": z["stds"]}
    if "all_curves" in z:
        m = z["all_curves"]
        w = m[:, int(m.shape[1] * (1 - FINAL_WINDOW_FRAC)):].mean(axis=1)
        out["cell"] = (float(w.mean()), float(w.std()))
    else:
        summary = run_dir / "summary.json"
        if summary.exists():
            s = json.loads(summary.read_text())
            if s.get("table1_final_reward_mean") is not None:
                out["cell"] = (float(s["table1_final_reward_mean"]),
                               float(s["table1_final_reward_std"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default=str(_RESULTS))
    ap.add_argument("--optidice_lunarlander", type=str, default=None,
                    help="Override the OptiDICE LunarLander run dir (e.g. an alpha-sweep result).")
    args = ap.parse_args()

    methods = [list(m) for m in METHODS]
    if args.optidice_lunarlander:
        for m in methods:
            if m[0] == "OptiDICE":
                m[2] = dict(m[2], lunarlander=args.optidice_lunarlander)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table_rows = []

    for env_name, env_key, stem, threshold, dataset_mean in ENVS:
        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        row = {"env": env_name}

        for label, color, dirs in methods:
            run_dir = _RESULTS / dirs[env_key]
            curve = load_curve(run_dir)
            if curve is None:
                print(f"[skip] {env_name} / {label}: no data in {run_dir}")
                row[label] = None
                continue
            # Off-GLADIUS is drawn last in z-order and heavier so it is not
            # buried where the baselines overlap it.
            ours = label == "Off-GLADIUS"
            ax.plot(curve["steps"], curve["means"], color=color, label=label,
                    linewidth=3.2 if ours else 1.8, zorder=10 if ours else 3)
            ax.fill_between(curve["steps"],
                            curve["means"] - curve["stds"],
                            curve["means"] + curve["stds"],
                            color=color, alpha=0.22 if ours else 0.12,
                            zorder=9 if ours else 2)
            row[label] = curve.get("cell")

        ax.axhline(dataset_mean, color="tab:green", linestyle="--", linewidth=1.5,
                   label=f"Dataset Mean Return ({dataset_mean:.0f})")
        ax.axhline(threshold, color="tab:orange", linestyle="--", linewidth=1.5,
                   label=f"Solved Threshold ({threshold:.0f})")

        ax.set_xlabel(XLABEL, fontsize=20)
        ax.set_ylabel("Average Episode Return", fontsize=20)
        ax.tick_params(axis="both", labelsize=16)
        ax.legend(loc="lower right", fontsize=9)
        fig.tight_layout()

        png = out_dir / f"{stem}.png"
        fig.savefig(png, dpi=200, bbox_inches="tight")
        fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved -> {png}  (+ .pdf)")
        table_rows.append(row)

    print(f"\nFinal-{int(FINAL_WINDOW_FRAC * 100)}% cells (mean +/- std over seeds):")
    print(f"{'Environment':16}" + "".join(f"{m[0]:>24}" for m in methods))
    for row in table_rows:
        line = f"{row['env']:16}"
        for label, _, _ in methods:
            cell = row.get(label)
            line += f"{'  n/a':>24}" if cell is None else f"{cell[0]:>15.2f} ± {cell[1]:<6.2f}"
        print(line)


if __name__ == "__main__":
    main()
