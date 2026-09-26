#!/usr/bin/env python
"""BC baseline for LunarLander-v3. Trained-and-rolled-out imitation policy."""
from __future__ import annotations

import argparse
from pathlib import Path

from bc_core import BCHyperparams, run_bc_experiment, default_results_dir, _REPO_ROOT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BC for LunarLander-v3.")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--dataset_path", type=str, default=str(_REPO_ROOT / "Dataset" / "D_LunarLander_medium_mixed_1m.npz"))
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--train_steps", type=int, default=5000)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--eval_episodes", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--grad_clip", type=float, default=10.0)
    p.add_argument("--output_dir", type=str, default=default_results_dir("lunarlander_bc_run"))
    return p.parse_args()


def main():
    args = parse_args()
    hp = BCHyperparams(hidden_dim=args.hidden_dim, lr=args.lr, train_steps=args.train_steps,
                        batch_size=args.batch_size, grad_clip=args.grad_clip)
    run_bc_experiment(
        env_id="LunarLander-v3", env_name="LunarLander-v3", dataset_path=Path(args.dataset_path),
        success_threshold=200.0, hp=hp, seeds=args.seeds, eval_every=args.eval_every,
        eval_episodes=args.eval_episodes, output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
