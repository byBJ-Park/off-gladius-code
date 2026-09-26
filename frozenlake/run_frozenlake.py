#!/usr/bin/env python
"""
Run Off-GLADIUS / BRM-FPI / SBEED on tabular FrozenLake-v1 8x8 (non-slippery)
and score each against the exact soft optimum Q*_lambda.

Reported per algorithm, over seeds:
    ||Q - Q*||^2_{2,pi*}   the paper's weighted value error (exact, not sampled)
    R_b(Q)                 empirical smoothed Bellman residual on the dataset
    greedy return          exact discounted return of greedy(Q)

Soft value iteration itself is the "answer key" row: it is the fixed point the
residual objectives are trying to reach, so its error is zero by construction
and its return is the ceiling every method is measured against.

Usage:
    python run_frozenlake.py --algos off_gladius brm_fpi sbeed --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import fl_core as fl

_HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tabular FrozenLake theory-verification runs.")
    p.add_argument("--algos", nargs="+", default=["off_gladius", "brm_fpi", "sbeed"],
                   choices=list(fl.TRAINERS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--temperature", type=float, default=0.001,
                   help="Entropy regularisation lambda; Q* is the soft optimum at this value.")
    p.add_argument("--is_slippery", action=argparse.BooleanOptionalAction, default=False)
    # dataset
    p.add_argument("--n_episodes", type=int, default=20000)
    p.add_argument("--expert_ratio", type=float, default=0.3)
    p.add_argument("--epsilon", type=float, default=0.2)
    p.add_argument("--data_seed", type=int, default=0)
    # training
    p.add_argument("--train_steps", type=int, default=30000)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--lr_q", type=float, default=3e-4)
    p.add_argument("--lr_dual", type=float, default=3e-3)
    p.add_argument("--dual_steps_per_q", type=int, default=5)
    p.add_argument("--outer_rounds", type=int, default=10, help="BRM-FPI only.")
    p.add_argument("--eta", type=float, default=0.1, help="SBEED only.")
    p.add_argument("--cql_alpha", type=float, default=1.0, help="CQL only.")
    p.add_argument("--target_update_freq", type=int, default=100, help="CQL only.")
    p.add_argument("--alpha", type=float, default=1.0, help="OptiDICE only.")
    p.add_argument("--lr_pi", type=float, default=1e-4, help="SBEED only.")
    p.add_argument("--init_scale", type=float, default=0.0,
                   help="Std of the random table initialisation; 0 starts from zeros (tabular only).")
    p.add_argument("--parameterization", type=str, default="tabular", choices=["tabular", "mlp"],
                   help="tabular: the table entries are the parameters (exact realizability). "
                        "mlp: a small network on the one-hot state (approximate).")
    p.add_argument("--param_clip", type=float, default=10.0,
                   help="Box constraint on parameters after each step, as in the deep runs.")
    p.add_argument("--hidden_dim", type=int, default=64, help="MLP width.")
    p.add_argument("--n_hidden", type=int, default=2, help="Number of MLP hidden layers.")
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--output_dir", type=str, default=str(_HERE / "results"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 74)
    print(f"  FrozenLake-v1 8x8  ({'slippery' if args.is_slippery else 'non-slippery'})"
          f"  gamma={args.gamma}  lambda={args.temperature}"
          f"  [{args.parameterization}]")
    print("=" * 74)

    env = fl.make_env(args.gamma, args.temperature, is_slippery=args.is_slippery)
    print(f"[1/3] Soft value iteration: {env.vi_iters} iters, final delta={env.vi_delta:.2e}")
    q_star_return = fl.greedy_policy_return(env, env.q_star)
    print(f"      Q* greedy discounted return = {q_star_return:.4f}"
          f"   |Q*|_max = {np.abs(env.q_star).max():.4f}")

    data = fl.collect_dataset(env, n_episodes=args.n_episodes, expert_ratio=args.expert_ratio,
                              epsilon=args.epsilon, seed=args.data_seed)
    covered = len(set(zip(data.s.tolist(), data.a.tolist())))
    print(f"[2/3] Dataset: {len(data):,} transitions | {len(data.episode_returns):,} episodes"
          f" | mean discounted return={data.episode_returns.mean():.4f}"
          f" | (s,a) covered {covered}/{fl.N_STATES * fl.N_ACTIONS}")

    cfg = fl.TrainConfig(
        train_steps=args.train_steps, batch_size=args.batch_size, lr_q=args.lr_q,
        lr_dual=args.lr_dual, dual_steps_per_q=args.dual_steps_per_q,
        init_scale=args.init_scale, eval_every=args.eval_every,
        outer_rounds=args.outer_rounds, eta=args.eta, lr_pi=args.lr_pi,
        cql_alpha=args.cql_alpha, target_update_freq=args.target_update_freq,
        alpha=args.alpha,
        parameterization=args.parameterization, param_clip=args.param_clip,
        hidden_dim=args.hidden_dim,
        n_hidden=args.n_hidden,
    )

    print(f"[3/3] Training {len(args.algos)} algorithm(s) x {len(args.seeds)} seed(s)"
          f" x {args.train_steps:,} steps ...")
    summary = {
        "env": "FrozenLake-v1 8x8",
        "is_slippery": bool(args.is_slippery),
        "gamma": args.gamma,
        "temperature": args.temperature,
        "parameterization": args.parameterization,
        "config": vars(args),
        "soft_vi": {"iters": env.vi_iters, "final_delta": env.vi_delta,
                    "greedy_return": q_star_return,
                    "q_error_sq": 0.0,
                    "bellman_residual": fl.empirical_bellman_residual(env, data, env.q_star)},
        "dataset": {"n_transitions": len(data),
                    "n_episodes": int(len(data.episode_returns)),
                    "mean_return": float(data.episode_returns.mean()),
                    "state_action_coverage": covered},
        "results": {},
    }
    np.save(out_dir / f"q_star_{tag}.npy", env.q_star)

    for algo in args.algos:
        per_seed = []
        for seed in args.seeds:
            out = fl.TRAINERS[algo](env, data, cfg, seed)
            final = out["log"][-1]
            per_seed.append(final)
            np.save(out_dir / f"q_{algo}_seed{seed}_{tag}.npy", out["q"])
            with (out_dir / f"log_{algo}_seed{seed}_{tag}.json").open("w") as fh:
                json.dump(out["log"], fh)
            print(f"  [{algo:12}] seed {seed}: ||Q-Q*||^2_pi* = {final['q_error_sq']:.6f}"
                  f"   R_b = {final['bellman_residual']:.6f}"
                  f"   greedy return = {final['greedy_return']:.4f}")

        err = np.array([d["q_error_sq"] for d in per_seed])
        res = np.array([d["bellman_residual"] for d in per_seed])
        ret = np.array([d["greedy_return"] for d in per_seed])
        summary["results"][algo] = {
            "seeds": args.seeds,
            "q_error_sq_mean": float(err.mean()), "q_error_sq_std": float(err.std()),
            "q_error_sq_per_seed": err.tolist(),
            "bellman_residual_mean": float(res.mean()), "bellman_residual_std": float(res.std()),
            "greedy_return_mean": float(ret.mean()), "greedy_return_std": float(ret.std()),
            "greedy_return_per_seed": ret.tolist(),
        }
        print(f"  [{algo:12}] ||Q-Q*||^2_pi* = {err.mean():.6f} +/- {err.std():.6f}"
              f"   greedy return = {ret.mean():.4f} +/- {ret.std():.4f}")

    path = out_dir / f"summary_{tag}.json"
    path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {path}")


if __name__ == "__main__":
    main()
