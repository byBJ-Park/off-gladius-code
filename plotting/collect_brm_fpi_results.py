#!/usr/bin/env python
"""
Copy the final 5-seed BRM-FPI (Antos et al. 2008) results out of Antos/results/
and into results/, normalized to the same layout every other algorithm uses:

    results/<env>_brm_fpi_run/
        summary.json                  (schema-matched to the CQL/OptiDICE runs)
        learning_curve_<tag>.npz      (steps, means, stds, all_curves, seeds)
        learning_curve_<tag>.json
        source_summary.json           (the untouched Antos summary, for provenance)

Only the 5-seed base runs are collected. The 2-seed `*_extra` runs are ignored:
the reported BRM-FPI numbers are 5 seeds, matching every other baseline.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parent
_ANTOS_RESULTS = _REPO_ROOT / "Antos" / "results"
_RESULTS = _REPO_ROOT / "results"

# (source summary, destination run dir, env id, success threshold)
# CartPole and Acrobot point at the best cell of the outer-round (K) sweep run
# for the rebuttal, so BRM-FPI is reported at its tuned setting rather than at
# the first configuration tried. LunarLander was already the tuned run.
SOURCES = [
    ("brm_fpi_CartPolev1_h5_K1/summary_20260818_200127.json", "cartpole_brm_fpi_run", "CartPole-v1", 475.0),
    ("lrgrid/lrq3e-4_lrh3e-4/summary_20260827_002659.json", "acrobot_brm_fpi_run", "Acrobot-v1", -100.0),
    ("brm_fpi_LunarLanderv3/summary_20260725_231416.json", "lunarlander_brm_fpi_run", "LunarLander-v3", 200.0),
]

FINAL_WINDOW_FRAC = 0.2

# Same panel layout the other algorithms' per-run plots use; brown keeps
# BRM-FPI distinct from Off-GLADIUS (red), OptiDICE (purple) and CQL (blue).
BRM_COLOR = "tab:brown"


def plot_learning_curve(steps, means, stds, dataset_mean, threshold,
                        out_path, env_name, n_seeds):
    fig, ax = plt.subplots(figsize=(7, 4))
    label = f"BRM-FPI (n={n_seeds})" if n_seeds > 1 else "BRM-FPI"
    ax.plot(steps, means, color=BRM_COLOR, label=label, linewidth=2)
    ax.fill_between(steps, means - stds, means + stds, color=BRM_COLOR, alpha=0.2)
    if dataset_mean is not None:
        ax.axhline(dataset_mean, color="tab:green", linestyle="--", linewidth=1.5,
                   label=f"Dataset Mean Return ({dataset_mean:.0f})")
    ax.axhline(threshold, color="tab:orange", linestyle="--", linewidth=1.5,
               label=f"Solved Threshold ({threshold:.0f})")
    # Same unit the other algorithms plot against: primal (Q) update count, not
    # total gradient updates. BRM-FPI issues h_steps_per_q dual updates on top of
    # each Q update, which the wall-clock table accounts for separately.
    ax.set_xlabel("Ascent-Descent Iteration")
    ax.set_ylabel("Average Episode Return")
    ax.set_title(env_name)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    for src_rel, dst_name, env_name, threshold in SOURCES:
        src = _ANTOS_RESULTS / src_rel
        if not src.exists():
            print(f"[skip] missing {src}")
            continue

        d = json.loads(src.read_text())
        out_dir = _RESULTS / dst_name
        out_dir.mkdir(parents=True, exist_ok=True)

        steps = np.array(d["learning_curve_steps"])
        seeds = d["seeds"]

        # Per-seed curves exist for the reruns; the LunarLander summary predates
        # that field, so fall back to the aggregate mean/std it does store.
        if "learning_curve_per_seed" in d:
            matrix = np.array(d["learning_curve_per_seed"], dtype=float)
            means = matrix.mean(axis=0)
            stds = matrix.std(axis=0)
        else:
            matrix = None
            means = np.array(d["learning_curve_mean"], dtype=float)
            stds = np.array(d["learning_curve_std"], dtype=float)

        # Last-20%-window average, the Table-1 cell convention used elsewhere.
        # The source summaries already store this as cell_{mean,std}_last_window,
        # computed per seed at run time, so prefer it: for the LunarLander run
        # the per-seed curves were not saved and it is the only correct source
        # for the std (averaging the per-step stds is a different quantity).
        window_start = max(0, int(len(steps) * (1 - FINAL_WINDOW_FRAC)))
        if d.get("cell_mean_last_window") is not None and d.get("cell_std_last_window") is not None:
            table1_mean = float(d["cell_mean_last_window"])
            table1_std = float(d["cell_std_last_window"])
        elif matrix is not None:
            per_seed_final = matrix[:, window_start:].mean(axis=1)
            table1_mean = float(per_seed_final.mean())
            table1_std = float(per_seed_final.std())
        else:
            raise ValueError(f"{src}: no per-seed curves and no cell_*_last_window fields")

        cfg = d.get("config", {})
        tag = datetime.now().strftime("%Y%m%d_%H%M%S")

        npz_kwargs = dict(steps=steps, means=means, stds=stds, seeds=np.array(seeds))
        if matrix is not None:
            npz_kwargs["all_curves"] = matrix
        np.savez(out_dir / f"learning_curve_{tag}.npz", **npz_kwargs)

        with (out_dir / f"learning_curve_{tag}.json").open("w") as fh:
            json.dump(
                {
                    "seeds": seeds,
                    "steps": steps.tolist(),
                    "means": means.tolist(),
                    "stds": stds.tolist(),
                    "all_curves": matrix.tolist() if matrix is not None else None,
                },
                fh,
            )

        summary = {
            "algorithm": "brm_fpi",
            "algorithm_full": "Bellman Residual Minimization based Fitted Policy Iteration (Antos et al. 2008)",
            "env": env_name,
            "seeds": seeds,
            "n_seeds": len(seeds),
            "gamma": d.get("gamma"),
            "config": cfg,
            "dataset_mean_return": d.get("bc_return"),
            "success_threshold": threshold,
            "final_mean_reward": float(means[-1]),
            "final_std_reward": float(stds[-1]),
            "table1_final_reward_mean": table1_mean,
            "table1_final_reward_std": table1_std,
            "table1_window_frac": FINAL_WINDOW_FRAC,
            "total_grad_updates": d.get("total_grad_updates"),
            "total_q_steps": d.get("total_q_steps"),
            "wall_clock_sec": d.get("wall_clock_sec"),
            "has_per_seed_curves": matrix is not None,
            "source": f"Antos/results/{src_rel}",
        }
        with (out_dir / "summary.json").open("w") as fh:
            json.dump(summary, fh, indent=2)

        shutil.copy2(src, out_dir / "source_summary.json")

        plot_learning_curve(
            steps=steps, means=means, stds=stds,
            dataset_mean=d.get("bc_return"), threshold=threshold,
            out_path=out_dir / f"learning_curve_{tag}.png",
            env_name=env_name, n_seeds=len(seeds),
        )

        print(
            f"[ok] {env_name:<16} -> results/{dst_name}/  "
            f"final={means[-1]:8.2f} +/- {stds[-1]:6.2f}   "
            f"last20%={table1_mean:8.2f} +/- {table1_std:6.2f}   "
            f"n_seeds={len(seeds)}  per_seed_curves={matrix is not None}"
        )


if __name__ == "__main__":
    main()
