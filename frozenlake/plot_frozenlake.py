#!/usr/bin/env python
"""
Figures for the tabular FrozenLake theory-verification runs.

    fl_value_error.png       value error against iteration
    fl_residual.png          Bellman residual against iteration
    fl_residual_vs_error.png the residual/value-error relation of Lemma A.6

Both read the per-seed logs written by run_frozenlake.py.

Usage:
    python plot_frozenlake.py [--results_dir DIR] [--tag TIMESTAMP]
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

_HERE = Path(__file__).resolve().parent

# Lemma A.5's constant, computed exactly for this MDP and dataset:
# C_Pi = max_{(s,a)} d^{pi*}(s,a) / d_D(s,a) over the support, and the prefactor
# (1 - sqrt(gamma e^{2 delta / lambda}))^-2 evaluated in the delta -> 0 limit,
# since the locality window here is (lambda/2) log(1/gamma) = 5.0e-6.
C_PI = 1163.5
C_LOC_THEORY = C_PI / (1.0 - np.sqrt(0.99)) ** 2

METHODS = [
    ("off_gladius", "Off-GLADIUS", "tab:red"),
    ("cql", "CQL", "tab:blue"),
    ("optidice", "OptiDICE", "tab:purple"),
    ("brm_fpi", "BRM-FPI", "tab:brown"),
    ("sbeed", "SBEED", "tab:olive"),
]


def load(results_dir: Path, tag: str, algo: str):
    files = sorted(glob.glob(str(results_dir / f"log_{algo}_seed*_{tag}.json")))
    if not files:
        return None
    logs = [json.loads(Path(f).read_text()) for f in files]
    steps = np.array([d["step"] for d in logs[0]], dtype=float)
    err = np.array([[d["q_error_sq"] for d in log] for log in logs])
    res = np.array([[d["bellman_residual"] for d in log] for log in logs])
    return steps, err, res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", type=str, default=str(_HERE / "results"))
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--methods", nargs="+", default=None,
                    help="Subset of algorithms to draw, in METHODS order "
                         "(default: every algorithm found in the results dir).")
    args = ap.parse_args()
    rd = Path(args.results_dir)

    tag = args.tag or sorted(glob.glob(str(rd / "summary_*.json")))[-1][-20:-5]
    summary = json.loads(Path(rd / f"summary_{tag}.json").read_text())
    floor = summary["soft_vi"]["bellman_residual"]
    wanted = set(args.methods) if args.methods else None
    loaded = [(lab, col, load(rd, tag, algo)) for algo, lab, col in METHODS
              if wanted is None or algo in wanted]
    loaded = [(lab, col, d) for lab, col, d in loaded if d is not None]

    # ── convergence: one figure per quantity ─────────────────────────────────
    panels = [
        ("value_error", 1, r"$\|Q - Q^*\|^2_{2,\pi^*}$", "fl_value_error"),
        ("residual", 2, r"Bellman residual  $\mathcal{R}_b(Q)$", "fl_residual"),
    ]
    for _, which, ylabel, stem in panels:
        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        for lab, col, d in loaded:
            steps, err, res = d
            y = err if which == 1 else res
            m, s = y.mean(axis=0), y.std(axis=0)
            ours = lab == "Off-GLADIUS"
            ax.plot(steps, m, color=col, linewidth=3.2 if ours else 2.0, label=lab, zorder=10 if ours else 3)
            ax.fill_between(steps, np.maximum(m - s, 1e-12), m + s, color=col, alpha=0.15)
        ax.set_yscale("log")
        ax.set_xlabel("Iteration", fontsize=20)
        ax.set_ylabel(ylabel, fontsize=20)
        ax.tick_params(axis="both", labelsize=16)
        if which == 2:
            # The residual of the exact soft optimum. Under stochastic dynamics
            # this is the double-sampling floor and worth drawing; under
            # deterministic ones it is zero to machine precision, and drawing it
            # would stretch the log axis over thirty decades, so it is stated in
            # text instead.
            # Under deterministic dynamics the floor is zero and is stated in
            # the caption rather than drawn.
            if floor > 1e-10:
                ax.axhline(floor, color="0.35", linestyle=":", linewidth=1.5,
                           label=r"$\mathcal{R}_b(Q^*)$ floor")
        ax.legend(loc="lower left", fontsize=14)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(rd.parent / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # ── Lemma A.6: value error against residual along the trajectory ─────────
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    slopes = {}
    all_x, all_y = [], []
    for lab, col, d in loaded:
        steps, err, res = d
        x, y = res.ravel(), err.ravel()
        keep = (x > 0) & (y > 0)
        ax.scatter(x[keep], y[keep], s=14, color=col, alpha=0.55, label=lab, edgecolors="none")
        # Where each method ends up, marked so the two stalled clumps in the
        # upper right can be told apart from each other.
        ax.scatter(res.mean(0)[-1], err.mean(0)[-1], marker="*", s=240, color=col,
                   edgecolors="black", linewidths=0.6, zorder=5)
        all_x.append(x[keep]); all_y.append(y[keep])
        # Lemma A.5 predicts slope 1 in these coordinates; the fit records what
        # the trajectories actually trace out. No reference line is drawn: the
        # lemma's constant, C_Pi/(1-sqrt(gamma))^2, is orders of magnitude above
        # this range, so any line placed near the data would be an arbitrary one.
        if keep.sum() >= 3:
            a, b = np.polyfit(np.log10(x[keep]), np.log10(y[keep]), 1)
            slopes[lab] = (a, 10.0 ** b)

    all_x = np.concatenate(all_x); all_y = np.concatenate(all_y)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(all_x.min() * 0.6, all_x.max() * 1.6)
    ax.set_ylim(all_y.min() * 0.5, all_y.max() * 2.0)
    ax.set_xlabel(r"Bellman residual  $\mathcal{R}_b(Q)$", fontsize=20)
    ax.set_ylabel(r"$\|Q - Q^*\|^2_{2,\pi^*}$", fontsize=20)
    ax.tick_params(axis="both", labelsize=16)
    ax.legend(loc="lower right", fontsize=14)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(rd.parent / f"fl_residual_vs_error.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved -> {rd.parent / 'fl_value_error.png'}  (+ .pdf)")
    print(f"Saved -> {rd.parent / 'fl_residual.png'}  (+ .pdf)")
    print(f"Saved -> {rd.parent / 'fl_residual_vs_error.png'}  (+ .pdf)")
    for lab, col, d in loaded:
        steps, err, res = d
        fit = slopes.get(lab)
        extra = f"  log-log slope={fit[0]:.2f}  C_loc~{fit[1]:.2f}" if fit else ""
        print(f"  {lab:12} final err={err[:, -1].mean():.5f}  final R_b={res[:, -1].mean():.6f}{extra}")


if __name__ == "__main__":
    main()
