#!/usr/bin/env python
"""
Gather the Off-GLADIUS ablation runs on LunarLander-v3 into results/ablation/,
and report which cells of each ablation grid are still missing.

Two one-dimensional ablations, sharing the main run as their common baseline
(lambda = 0.1, xi_steps_per_q = 10):

    temperature:  lambda in {0.01, 0.1, 1.0}   at xi_steps_per_q = 10
    ascent steps: xi_steps_per_q in {1, 5, 10, 20}  at lambda = 0.1

Each collected cell becomes results/ablation/<ablation>/<cell>/ holding the
learning curve, a summary.json in the usual schema, and a note recording which
run it came from. Cells with no run yet are listed as missing so the remaining
experiments are explicit.
"""
from __future__ import annotations

import glob
import json
import shutil
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent
_RESULTS = _REPO_ROOT / "results"
_ABL = _RESULTS / "ablation"

ENV = "LunarLander-v3"
THRESHOLD = 200.0
DATASET_MEAN = 13.58
FINAL_WINDOW_FRAC = 0.2

BASELINE_RUN = "lunarlander_off_gladius_run"  # lambda=0.1, xi=10, the main-table run

# ablation -> cell label -> (source run dir or None, config dict)
_ABL_RUNS = "ablation_runs"

GRIDS = {
    "temperature_lambda": {
        "lam0.01": (f"{_ABL_RUNS}/lunarlander_og_lam0.01_xi10", {"lmbda": 0.01, "xi_steps_per_q": 10}),
        "lam0.1": (BASELINE_RUN, {"lmbda": 0.1, "xi_steps_per_q": 10}),
        "lam1.0": (f"{_ABL_RUNS}/lunarlander_og_lam1.0_xi10", {"lmbda": 1.0, "xi_steps_per_q": 10}),
    },
    "xi_steps": {
        "xi1": (f"{_ABL_RUNS}/lunarlander_og_lam0.1_xi1", {"lmbda": 0.1, "xi_steps_per_q": 1}),
        "xi5": (f"{_ABL_RUNS}/lunarlander_og_lam0.1_xi5", {"lmbda": 0.1, "xi_steps_per_q": 5}),
        "xi10": (BASELINE_RUN, {"lmbda": 0.1, "xi_steps_per_q": 10}),
        "xi20": (f"{_ABL_RUNS}/lunarlander_og_lam0.1_xi20", {"lmbda": 0.1, "xi_steps_per_q": 20}),
    },
}

COMMON = {"lr_q": 3e-4, "lr_xi": 3e-3, "batch_size": 1024,
          "train_steps": 50000, "param_clip": 200.0, "seeds": [0, 1, 2, 3, 4]}


def load_curve(run_dir: Path):
    files = sorted(glob.glob(str(run_dir / "learning_curve_*.npz")))
    if not files:
        return None, None
    return np.load(files[-1]), Path(files[-1])


def main() -> None:
    _ABL.mkdir(parents=True, exist_ok=True)
    manifest = {"env": ENV, "solved_threshold": THRESHOLD,
                "dataset_mean_return": DATASET_MEAN,
                "final_window_frac": FINAL_WINDOW_FRAC,
                "common": COMMON, "ablations": {}}

    for ablation, cells in GRIDS.items():
        out_root = _ABL / ablation
        out_root.mkdir(parents=True, exist_ok=True)
        entry = {}

        for cell, (src_name, cfg) in cells.items():
            if src_name is None:
                entry[cell] = {"status": "missing", "config": cfg}
                print(f"[--] {ablation}/{cell}: MISSING")
                continue

            src = _RESULTS / src_name
            z, npz_path = load_curve(src)
            if z is None:
                entry[cell] = {"status": "missing", "config": cfg,
                               "note": f"no learning_curve in {src_name}"}
                print(f"[--] {ablation}/{cell}: no curve in {src_name}")
                continue

            out_dir = out_root / cell
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(npz_path, out_dir / npz_path.name)

            m = z["all_curves"]
            w = m[:, int(m.shape[1] * (1 - FINAL_WINDOW_FRAC)):].mean(axis=1)
            summary = {
                "algorithm": "off_gladius",
                "env": ENV,
                "ablation": ablation,
                "cell": cell,
                "config": {**COMMON, **cfg},
                "seeds": z["seeds"].tolist(),
                "n_seeds": int(len(z["seeds"])),
                "final_mean_reward": float(z["means"][-1]),
                "final_std_reward": float(z["stds"][-1]),
                "table1_final_reward_mean": float(w.mean()),
                "table1_final_reward_std": float(w.std()),
                "table1_window_frac": FINAL_WINDOW_FRAC,
                "source_run": f"results/{src_name}/{npz_path.name}",
            }
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
            entry[cell] = {"status": "collected", "config": cfg,
                           "last20_mean": summary["table1_final_reward_mean"],
                           "last20_std": summary["table1_final_reward_std"],
                           "source_run": summary["source_run"]}
            print(f"[ok] {ablation}/{cell}: {w.mean():.2f} ± {w.std():.2f}  "
                  f"(from {src_name})")

        manifest["ablations"][ablation] = entry

    (_ABL / "manifest.json").write_text(json.dumps(manifest, indent=2))

    missing = [(a, c) for a, cells in manifest["ablations"].items()
               for c, v in cells.items() if v["status"] == "missing"]
    print(f"\nManifest -> {_ABL / 'manifest.json'}")
    print(f"Collected {sum(1 for a, cells in manifest['ablations'].items() for v in cells.values() if v['status']=='collected')}"
          f" cell(s), {len(missing)} still to run:")
    for a, c in missing:
        cfg = GRIDS[a][c][1]
        print(f"   {a}/{c}: lmbda={cfg['lmbda']}  xi_steps_per_q={cfg['xi_steps_per_q']}")


if __name__ == "__main__":
    main()
