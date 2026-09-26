#!/usr/bin/env python
"""
Shared Behavior Cloning (BC) baseline core.

Trains a discrete-action policy via supervised cross-entropy classification
on the offline dataset's (s,a) pairs, then evaluates it by environment
rollout — a real trained-and-rolled-out BC baseline, as opposed to just
reporting the dataset's raw mean episode return (which only reflects the
*data-collection* policy's performance, not what a function-approximated
imitator actually achieves).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym

_REPO_ROOT = Path(__file__).resolve().parent


def to_python_types(obj):
    if isinstance(obj, dict):
        return {k: to_python_types(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_python_types(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def default_results_dir(run_name: str) -> str:
    return str(_REPO_ROOT / "results" / run_name)


def resolve_results_dir(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    candidate = _REPO_ROOT / "results" / p
    if candidate.exists():
        return candidate
    return _REPO_ROOT / p


def _init_mlp(net: nn.Sequential, output_gain: float):
    linears = [m for m in net if isinstance(m, nn.Linear)]
    for i, m in enumerate(linears):
        gain = output_gain if i == len(linears) - 1 else math.sqrt(2)
        nn.init.orthogonal_(m.weight, gain=gain)
        nn.init.constant_(m.bias, 0.0)


class PolicyNetwork(nn.Module):
    """obs_dim -> hidden -> hidden -> n_actions (logits)"""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )
        _init_mlp(self.net, output_gain=0.01)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


@dataclass
class BCHyperparams:
    hidden_dim: int
    lr: float
    train_steps: int
    batch_size: int
    grad_clip: float


def train_bc(
    trans_s: np.ndarray,
    trans_a: np.ndarray,
    policy_net: PolicyNetwork,
    hp: BCHyperparams,
    device: torch.device,
    seed: int,
    eval_every: int = 0,
    eval_callback=None,
) -> dict:
    n_trans = len(trans_s)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(policy_net.parameters(), lr=hp.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp.train_steps, eta_min=hp.lr / 10)

    learning_curve: list[tuple[int, float]] = []
    last_loss = float("nan")
    last_acc = float("nan")

    for step in range(1, hp.train_steps + 1):
        idx = rng.integers(0, n_trans, size=hp.batch_size)
        s = torch.tensor(trans_s[idx], dtype=torch.float32, device=device)
        a = torch.tensor(trans_a[idx], dtype=torch.long, device=device)

        logits = policy_net(s)
        loss = F.cross_entropy(logits, a)

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy_net.parameters(), hp.grad_clip)
        opt.step()
        sched.step()

        last_loss = float(loss.item())
        with torch.no_grad():
            last_acc = float((logits.argmax(dim=-1) == a).float().mean().item())

        if step % 500 == 0 or step == 1:
            print(f"  step {step:6d}/{hp.train_steps}  loss={last_loss:.4f}  acc={last_acc:.3f}")

        if eval_every > 0 and eval_callback is not None and step % eval_every == 0:
            r_eval = eval_callback(step)
            learning_curve.append((int(step), float(r_eval)))
            print(f"  [eval] step={step}  mean_reward={r_eval:.2f}")

    return {"learning_curve": learning_curve, "final_loss": last_loss, "final_acc": last_acc}


def evaluate_policy_rollouts(
    env, policy_net: PolicyNetwork, episodes: int, seed: int, device: torch.device,
    obs_mean: np.ndarray, obs_std: np.ndarray,
) -> float:
    policy_net.eval()
    ep_rewards = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total_r = False, 0.0
        while not done:
            obs_norm = (obs - obs_mean) / obs_std
            with torch.no_grad():
                logits = policy_net(torch.tensor(obs_norm[None], dtype=torch.float32, device=device))
                action = int(torch.argmax(logits, dim=-1).item())
            obs, r, term, trunc, _ = env.step(action)
            done = term or trunc
            total_r += float(r)
        ep_rewards.append(total_r)
    policy_net.train()
    return float(np.mean(ep_rewards))


def plot_learning_curve(steps, means, stds, dataset_mean, solved_threshold, out_path, env_name, n_seeds=1):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    color = "tab:green"
    label = f"BC (n={n_seeds})" if n_seeds > 1 else "BC"
    ax.plot(steps, means, color=color, label=label, linewidth=2)
    ax.fill_between(steps, means - stds, means + stds, color=color, alpha=0.2)
    ax.axhline(dataset_mean, color="tab:gray", linestyle=":", linewidth=1.5, label=f"Dataset Mean Return ({dataset_mean:.0f})")
    ax.axhline(solved_threshold, color="tab:orange", linestyle="--", linewidth=1.5, label=f"Solved Threshold ({solved_threshold:.0f})")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Average Episode Return")
    ax.set_title(env_name)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  [plot] Saved -> {out_path}")


def run_single_seed(
    seed: int, env_id: str, hp: BCHyperparams,
    trans_s, trans_a, n_obs: int, n_actions: int, device: torch.device,
    eval_every: int, eval_episodes: int, obs_mean: np.ndarray, obs_std: np.ndarray,
) -> list[tuple[int, float]]:
    np.random.seed(seed)
    torch.manual_seed(seed)

    policy_net = PolicyNetwork(n_obs, n_actions, hp.hidden_dim).to(device)
    eval_env = gym.make(env_id)

    def _eval_callback(step: int) -> float:
        return evaluate_policy_rollouts(
            env=eval_env, policy_net=policy_net, episodes=eval_episodes,
            seed=seed + step, device=device, obs_mean=obs_mean, obs_std=obs_std,
        )

    curve_init = []
    if eval_every > 0:
        curve_init = [(0, float(_eval_callback(0)))]

    train_logs = train_bc(
        trans_s=trans_s, trans_a=trans_a, policy_net=policy_net, hp=hp, device=device,
        seed=seed + 303, eval_every=eval_every, eval_callback=_eval_callback if eval_every > 0 else None,
    )
    eval_env.close()
    return curve_init + train_logs["learning_curve"]


def run_bc_experiment(
    env_id: str, env_name: str, dataset_path: Path, success_threshold: float,
    hp: BCHyperparams, seeds: list[int], eval_every: int, eval_episodes: int,
    output_dir: Path, final_window_frac: float = 0.2,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = resolve_results_dir(str(output_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"  BC (behavior cloning)  —  {env_name}")
    print("=" * 70)
    print(f"  Output : {out_dir}")
    print(f"  seeds={seeds}  device={device}")

    env = gym.make(env_id)
    n_obs = int(env.observation_space.shape[0])
    n_actions = int(env.action_space.n)
    env.close()
    print(f"  n_obs={n_obs}  n_actions={n_actions}")

    print(f"\n[1/3] Loading dataset from {dataset_path} ...")
    data = np.load(dataset_path)
    trans_s = data["obs"].astype(np.float32)
    trans_a = data["act"].astype(np.int64)
    ep_returns = data["episode_returns"]
    print(f"      {len(trans_s):,} transitions | {len(ep_returns)} episodes  mean_return={ep_returns.mean():.2f}")

    obs_mean = trans_s.mean(axis=0)
    obs_std = trans_s.std(axis=0).clip(min=1e-8)
    trans_s = (trans_s - obs_mean) / obs_std
    print(f"  obs_mean={obs_mean.round(3)}  obs_std={obs_std.round(3)}")

    print(f"\n[2/3] Training {len(seeds)} seeds x {hp.train_steps} steps ...")
    t0 = time.time()
    all_curves = []
    for i, seed in enumerate(seeds):
        print(f"\n  -- Seed {seed} ({i+1}/{len(seeds)}) --")
        curve = run_single_seed(
            seed=seed, env_id=env_id, hp=hp, trans_s=trans_s, trans_a=trans_a,
            n_obs=n_obs, n_actions=n_actions, device=device,
            eval_every=eval_every, eval_episodes=eval_episodes, obs_mean=obs_mean, obs_std=obs_std,
        )
        all_curves.append(curve)
        print(f"  Seed {seed} done. final_reward={curve[-1][1]:.2f}")
    print(f"\n  All seeds done in {time.time() - t0:.1f}s.")

    print("\n[3/3] Aggregating and plotting ...")
    steps = [x[0] for x in all_curves[0]]
    matrix = np.array([[x[1] for x in c] for c in all_curves])
    agg_means = matrix.mean(axis=0)
    agg_stds = matrix.std(axis=0)

    window_start = max(0, int(len(steps) * (1 - final_window_frac)))
    per_seed_final = matrix[:, window_start:].mean(axis=1)
    table1_mean = float(per_seed_final.mean())
    table1_std = float(per_seed_final.std())

    tag = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_bs{hp.batch_size}"

    np.savez(
        out_dir / f"learning_curve_{tag}.npz",
        steps=np.array(steps), means=agg_means, stds=agg_stds, all_curves=matrix, seeds=np.array(seeds),
    )

    plot_learning_curve(
        steps=steps, means=agg_means, stds=agg_stds, dataset_mean=float(ep_returns.mean()),
        solved_threshold=success_threshold, out_path=out_dir / f"learning_curve_{tag}.png",
        env_name=env_name, n_seeds=len(seeds),
    )

    results = {
        "algorithm": "bc", "env": env_name, "seeds": seeds, "hidden_dim": int(hp.hidden_dim),
        "dataset_path": str(dataset_path), "dataset_mean_return": float(ep_returns.mean()),
        "success_threshold": float(success_threshold), "train_steps": int(hp.train_steps),
        "batch_size": int(hp.batch_size), "lr": float(hp.lr),
        "final_mean_reward": float(agg_means[-1]), "final_std_reward": float(agg_stds[-1]),
        "table1_final_reward_mean": table1_mean, "table1_final_reward_std": table1_std,
        "table1_window_frac": float(final_window_frac),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(to_python_types(results), fh, indent=2)

    print(f"\nResults saved to {out_dir}/")
    print(f"  final mean={agg_means[-1]:.2f} +/- {agg_stds[-1]:.2f}  (dataset mean was {ep_returns.mean():.2f})")
    print(f"  Table-1 cell: {table1_mean:.2f} +/- {table1_std:.2f}  (n={len(seeds)} seeds)")
