from __future__ import annotations

import argparse
from pathlib import Path

from sbeed_core import SbeedHyperparams, run_sbeed_experiment, default_results_dir, _REPO_ROOT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SBEED for LunarLander-v3.")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--eta", type=float, default=0.1)
    p.add_argument("--dataset_path", type=str, default=str(_REPO_ROOT / "Dataset" / "D_LunarLander_medium_mixed_1m.npz"))
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--train_steps", type=int, default=50000)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--eval_episodes", type=int, default=20)
    p.add_argument("--rho_steps_per_update", type=int, default=10)
    p.add_argument("--rho_prefit_steps", type=int, default=0,
                   help="Regression steps fitting rho before training; 0 = Algorithm 2 as written.")
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--lr_v", type=float, default=3e-4)
    p.add_argument("--lr_pi", type=float, default=1e-4)
    p.add_argument("--lr_rho", type=float, default=3e-3)
    p.add_argument("--grad_clip", type=float, default=10.0)
    p.add_argument("--param_clip", type=float, default=200.0)
    p.add_argument("--output_dir", type=str, default=default_results_dir("lunarlander_sbeed_run"))
    return p.parse_args()


def main():
    args = parse_args()
    hp = SbeedHyperparams(
        gamma=args.gamma,
        lam=args.lam,
        eta=args.eta,
        hidden_dim=args.hidden_dim,
        lr_v=args.lr_v,
        lr_pi=args.lr_pi,
        lr_rho=args.lr_rho,
        train_steps=args.train_steps,
        rho_steps_per_update=args.rho_steps_per_update,
        rho_prefit_steps=args.rho_prefit_steps,
        batch_size=args.batch_size,
        grad_clip=args.grad_clip,
        param_clip=args.param_clip,
    )
    run_sbeed_experiment(
        env_id="LunarLander-v3",
        env_name="LunarLander-v3",
        dataset_path=Path(args.dataset_path),
        success_threshold=200.0,
        hp=hp,
        seeds=args.seeds,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        normalize_obs=True,
        output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
