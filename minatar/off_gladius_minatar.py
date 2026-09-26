#!/usr/bin/env python
"""
Off-Gladius for MinAtar (breakout / freeway / space_invaders).
Same algorithm as the control-task scripts; the Q and xi networks use the MinAtar DQN conv encoder and observations are the raw (C,10,10) binary frames.

Algorithm:  Offline Gladius (SGDA on the smoothed Bellman-residual objective)
Network:    MLP  obs_dim -> 128 -> 128 -> n_actions  (both Q and xi)
Dataset:    Fixed offline dataset (npz file, pre-collected)

Usage:
    python off_gladius_lunarlander.py [options]
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from minatar_env import make_minatar

# ══════════════════════════════════════════════════════════════════════════════
# §1  Utility: softmax, value, policy
# ══════════════════════════════════════════════════════════════════════════════


def softmax_temperature_1d(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Softmax with temperature; temperature=0 → one-hot argmax."""
    if temperature <= 0.0:
        out = np.zeros_like(logits, dtype=np.float64)
        out[int(np.argmax(logits))] = 1.0
        return out
    x = logits / temperature
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def bellman_value_batch(q_values: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Soft Bellman value for a batch of Q-vectors.  Shape: (B, A) -> (B,)
      temperature > 0 : T * log(sum(exp(Q/T)))
      temperature = 0 : max_a Q(s,a)
    """
    if temperature <= 0.0:
        return q_values.max(dim=-1).values
    return temperature * torch.logsumexp(q_values / temperature, dim=-1)


def select_action_from_q(
    q_values: np.ndarray, temperature: float, rng: np.random.Generator
) -> int:
    """Sample one action from a 1-D Q-value vector."""
    if temperature <= 0.0:
        return int(np.argmax(q_values))
    probs = softmax_temperature_1d(q_values.astype(np.float64), temperature)
    return int(rng.choice(len(probs), p=probs))


# ══════════════════════════════════════════════════════════════════════════════
# §2  Path helpers
# ══════════════════════════════════════════════════════════════════════════════


_REPO_ROOT = Path(__file__).resolve().parent.parent  # repository root (holds Dataset/ and results/)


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


# ══════════════════════════════════════════════════════════════════════════════
# §3  JSON / numpy serialisation helper
# ══════════════════════════════════════════════════════════════════════════════


def to_python_types(obj):
    """Recursively convert numpy scalars / arrays to native Python types."""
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


# ══════════════════════════════════════════════════════════════════════════════
# §4  Training-log helper
# ══════════════════════════════════════════════════════════════════════════════


class TrainLogger:
    """Accumulates per-step scalar logs and returns a compact dict."""

    def __init__(self, log_every: int = 100):
        self._log_every = log_every
        self._series: dict[str, list[tuple[int, float]]] = {}

    def record(self, step: int, **kwargs: float):
        if step == 1 or step % self._log_every == 0:
            for key, val in kwargs.items():
                self._series.setdefault(key, []).append((step, val))

    def to_dict(self) -> dict[str, list[tuple[int, float]]]:
        return dict(self._series)


# ══════════════════════════════════════════════════════════════════════════════
# §5  Setup documentation writer
# ══════════════════════════════════════════════════════════════════════════════


def write_setup_documentation(out_dir: Path, args: argparse.Namespace) -> Path:
    doc_path = out_dir / "setup.txt"
    lines = ["Off-Gladius LunarLander — Experiment Setup\n", "=" * 60 + "\n"]
    for k, v in sorted(vars(args).items()):
        lines.append(f"  {k}: {v}\n")
    doc_path.write_text("".join(lines), encoding="utf-8")
    return doc_path


# ══════════════════════════════════════════════════════════════════════════════
# §6  Neural network
# ══════════════════════════════════════════════════════════════════════════════


class QNetwork(nn.Module):
    """MinAtar DQN encoder for both Q and xi: conv 16@3x3 -> ReLU -> flatten -> hidden -> ReLU -> n_actions.
    `obs_dim` is the number of input channels of the (C, 10, 10) frame."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128, activation: str = "relu"):
        super().__init__()
        act = {"relu": nn.ReLU, "elu": nn.ELU}[activation]
        self.net = nn.Sequential(
            nn.Conv2d(obs_dim, 16, kernel_size=3, stride=1),
            act(),
            nn.Flatten(),
            nn.Linear(16 * 8 * 8, hidden_dim),
            act(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ══════════════════════════════════════════════════════════════════════════════
# §7  Xi pre-fit: empirical next-value regression
# ══════════════════════════════════════════════════════════════════════════════


def prefit_xi_empirical_vnext_mean(
    xi_net: QNetwork,
    q_net: QNetwork,
    trans_s: np.ndarray,
    trans_a: np.ndarray,
    trans_s_next: np.ndarray,
    trans_done: np.ndarray,
    temperature: float,
    steps: int,
    batch_size: int,
    lr: float,
    grad_clip: float,
    device: torch.device,
    seed: int,
) -> float:
    """Pre-fit xi(s,a) ← V^Q(s') via MSE regression. Returns final loss."""
    opt = torch.optim.Adam(xi_net.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    n = len(trans_s)
    last_loss = float("nan")

    for _ in range(steps):
        idx = rng.integers(0, n, size=batch_size)
        s_b = torch.tensor(trans_s[idx], dtype=torch.float32, device=device)
        a_b = torch.tensor(trans_a[idx], dtype=torch.long, device=device)
        s_next_b = torch.tensor(trans_s_next[idx], dtype=torch.float32, device=device)
        done_b = torch.tensor(trans_done[idx], dtype=torch.bool, device=device)

        with torch.no_grad():
            nv_raw = bellman_value_batch(q_net(s_next_b), temperature)
            next_v = torch.where(done_b, torch.zeros_like(nv_raw), nv_raw)

        xi_pred = xi_net(s_b).gather(1, a_b.unsqueeze(1)).squeeze(1)
        loss = F.mse_loss(xi_pred, next_v)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(xi_net.parameters(), grad_clip)
        opt.step()
        last_loss = float(loss.item())

    return last_loss


# ══════════════════════════════════════════════════════════════════════════════
# §8  Off-Gladius training loop
# ══════════════════════════════════════════════════════════════════════════════


def train_off_gladius(
    trans_s: np.ndarray,
    trans_a: np.ndarray,
    trans_r: np.ndarray,
    trans_s_next: np.ndarray,
    trans_done: np.ndarray,
    q_net: QNetwork,
    xi_net: QNetwork,
    n_actions: int,
    gamma: float,
    temperature: float,
    lr_q: float,
    lr_xi: float,
    steps: int,
    xi_steps_per_q: int,
    batch_size: int,
    grad_clip: float,
    param_clip: float,
    q_objective_transform: str,
    device: torch.device,
    seed: int,
    log_every: int = 100,
    eval_every: int = 0,
    eval_callback=None,
) -> dict:
    """
    Alternating SGDA on the smoothed Bellman-residual objective:
        f = E[ (r + γV(s') - Q(s,a))² - γ²(V(s') - ξ(s,a))² ]

    xi ascent (xi_steps_per_q steps) then Q descent (1 step).
    """
    if steps < 1 or xi_steps_per_q < 1 or batch_size < 1:
        raise ValueError("steps, xi_steps_per_q, batch_size must be ≥ 1")

    n_trans = len(trans_s)
    rng = np.random.default_rng(seed)
    opt_q = torch.optim.Adam(q_net.parameters(), lr=lr_q)
    opt_xi = torch.optim.Adam(xi_net.parameters(), lr=lr_xi)
    sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_q, T_max=steps, eta_min=lr_q / 10
    )
    sched_xi = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_xi, T_max=steps, eta_min=lr_xi / 10
    )
    logger = TrainLogger(log_every=log_every)

    last_q_obj = last_q_obj_raw = last_td_loss = float("nan")
    last_xi_loss = last_q_gnorm = last_xi_gnorm = float("nan")
    learning_curve: list[tuple[int, float]] = []

    for step in range(1, steps + 1):

        # ── xi ascent ────────────────────────────────────────────────────────
        for _ in range(xi_steps_per_q):
            xi_idx = rng.integers(0, n_trans, size=batch_size)
            s_xi = torch.tensor(trans_s[xi_idx], dtype=torch.float32, device=device)
            a_xi = torch.tensor(trans_a[xi_idx], dtype=torch.long, device=device)
            sn_xi = torch.tensor(
                trans_s_next[xi_idx], dtype=torch.float32, device=device
            )
            done_xi = torch.tensor(trans_done[xi_idx], dtype=torch.bool, device=device)

            with torch.no_grad():
                nv_raw = bellman_value_batch(q_net(sn_xi), temperature)
                next_v = torch.where(done_xi, torch.zeros_like(nv_raw), nv_raw)

            xi_pred = xi_net(s_xi).gather(1, a_xi.unsqueeze(1)).squeeze(1)
            xi_loss = F.mse_loss(xi_pred, next_v)

            opt_xi.zero_grad()
            xi_loss.backward()
            last_xi_gnorm = float(
                sum(
                    p.grad.data.norm(2).item() ** 2
                    for p in xi_net.parameters()
                    if p.grad is not None
                )
                ** 0.5
            )
            torch.nn.utils.clip_grad_norm_(xi_net.parameters(), grad_clip)
            opt_xi.step()
            with torch.no_grad():
                for p in xi_net.parameters():
                    p.clamp_(-param_clip, param_clip)
            last_xi_loss = float(xi_loss.item())

        # ── Q descent ────────────────────────────────────────────────────────
        q_idx = rng.integers(0, n_trans, size=batch_size)
        s_b = torch.tensor(trans_s[q_idx], dtype=torch.float32, device=device)
        a_b = torch.tensor(trans_a[q_idx], dtype=torch.long, device=device)
        r_b = torch.tensor(trans_r[q_idx], dtype=torch.float32, device=device)
        sn_b = torch.tensor(trans_s_next[q_idx], dtype=torch.float32, device=device)
        done_b = torch.tensor(trans_done[q_idx], dtype=torch.bool, device=device)

        q_sa = q_net(s_b).gather(1, a_b.unsqueeze(1)).squeeze(1)
        nv_raw_b = bellman_value_batch(q_net(sn_b), temperature)
        next_v_b = torch.where(done_b, torch.zeros_like(nv_raw_b), nv_raw_b)

        with torch.no_grad():
            xi_sa = xi_net(s_b).gather(1, a_b.unsqueeze(1)).squeeze(1)

        diff = next_v_b - xi_sa
        td = r_b + gamma * next_v_b - q_sa
        sample_objective = td * td - (gamma**2) * (diff * diff)

        last_td_loss = float((td * td).mean().item())
        last_q_obj_raw = float(sample_objective.mean().item())

        if q_objective_transform == "abs":
            q_loss = sample_objective.abs().mean()
            last_q_obj = float(q_loss.item())
        else:
            q_loss = sample_objective.mean()
            last_q_obj = last_q_obj_raw

        opt_q.zero_grad()
        q_loss.backward()
        last_q_gnorm = float(
            sum(
                p.grad.data.norm(2).item() ** 2
                for p in q_net.parameters()
                if p.grad is not None
            )
            ** 0.5
        )
        torch.nn.utils.clip_grad_norm_(q_net.parameters(), grad_clip)
        opt_q.step()
        sched_q.step()
        sched_xi.step()
        with torch.no_grad():
            for p in q_net.parameters():
                p.clamp_(-param_clip, param_clip)

        logger.record(
            step,
            q_objective=last_q_obj,
            q_objective_raw=last_q_obj_raw,
            td_loss=last_td_loss,
            xi_loss=last_xi_loss,
            q_grad_norm=last_q_gnorm,
            xi_grad_norm=last_xi_gnorm,
        )

        if step % 500 == 0 or step == 1:
            print(
                f"  step {step:5d}/{steps}"
                f"  q_obj={last_q_obj:+.4f}"
                f"  td={last_td_loss:.4f}"
                f"  xi={last_xi_loss:.4f}"
                f"  |∇Q|={last_q_gnorm:.3f}"
                f"  |∇ξ|={last_xi_gnorm:.3f}"
            )

        if eval_every > 0 and eval_callback is not None and step % eval_every == 0:
            eval_result = eval_callback(step)
            learning_curve.append((int(step), float(eval_result)))
            print(f"  [eval] step={step}  mean_reward={eval_result:.2f}")

    info = logger.to_dict()
    info.update(
        {
            "iterations_completed": int(steps),
            "xi_steps_per_q": int(xi_steps_per_q),
            "q_objective_transform": q_objective_transform,
            "n_transitions": int(n_trans),
            "final_q_objective": float(last_q_obj),
            "final_q_objective_raw": float(last_q_obj_raw),
            "final_td_loss": float(last_td_loss),
            "final_xi_loss": float(last_xi_loss),
            "final_q_grad_norm": float(last_q_gnorm),
            "final_xi_grad_norm": float(last_xi_gnorm),
            "learning_curve": learning_curve,
        }
    )
    return info


# ══════════════════════════════════════════════════════════════════════════════
# §9  Policy evaluation
# ══════════════════════════════════════════════════════════════════════════════


def evaluate_q_policy_rollouts(
    env,
    q_net: QNetwork,
    episodes: int,
    gamma: float,
    policy_temperature: float,
    seed: int,
    device: torch.device,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    success_threshold: float = 200.0,
) -> dict:
    """Evaluate the learned Q policy by environment rollout."""
    q_net.eval()
    rng = np.random.default_rng(seed)
    ep_rewards: list[float] = []
    disc_returns: list[float] = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        total_r = disc_ret = 0.0
        discount = 1.0
        done = False

        while not done:
            obs_norm = (obs - obs_mean) / obs_std
            with torch.no_grad():
                q_vals = (
                    q_net(
                        torch.tensor(obs_norm[None], dtype=torch.float32, device=device)
                    )
                    .cpu()
                    .numpy()[0]
                )
            action = select_action_from_q(q_vals, policy_temperature, rng)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_r += float(reward)
            disc_ret += discount * float(reward)
            discount *= gamma

        ep_rewards.append(total_r)
        disc_returns.append(disc_ret)

    q_net.train()
    rewards_arr = np.array(ep_rewards)
    return {
        "mean_episode_reward": float(rewards_arr.mean()),
        "std_episode_reward": float(rewards_arr.std()),
        "min_episode_reward": float(rewards_arr.min()),
        "max_episode_reward": float(rewards_arr.max()),
        "mean_discounted_return": float(np.mean(disc_returns)),
        "success_rate": float(np.mean(rewards_arr >= success_threshold)),
        "episodes": int(episodes),
        "policy_temperature": float(policy_temperature),
    }


# ══════════════════════════════════════════════════════════════════════════════
# §9b  Dataset value statistics (Exp 1, Table 2: std(V) smoothness probe)
# ══════════════════════════════════════════════════════════════════════════════


def compute_value_std_stats(
    q_net: QNetwork,
    trans_s: np.ndarray,
    temperature: float,
    device: torch.device,
    batch_size: int = 8192,
) -> dict:
    """
    mean/std of V^Q(s) = bellman_value_batch(Q(s), temperature) over all
    dataset states. The debiasing term penalizes Var[V(s')|s,a], so a flatter
    (lower-std) V under Naive BRM vs Off-Gladius is the direct mechanistic
    signature of the bias acting as a smoothness penalty.
    """
    q_net.eval()
    values = []
    with torch.no_grad():
        for i in range(0, len(trans_s), batch_size):
            s_b = torch.tensor(
                trans_s[i : i + batch_size], dtype=torch.float32, device=device
            )
            v = bellman_value_batch(q_net(s_b), temperature)
            values.append(v.cpu().numpy())
    q_net.train()
    values = np.concatenate(values)
    return {"mean": float(values.mean()), "std": float(values.std())}


# ══════════════════════════════════════════════════════════════════════════════
# §10  Argument parser
# ══════════════════════════════════════════════════════════════════════════════


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Off-Gladius for MinAtar. "
        "Trains Q via alternating SGDA on the smoothed Bellman-residual objective."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="List of random seeds for multi-seed runs.",
    )
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--train_temperature", type=float, default=0.1)
    parser.add_argument("--eval_temperature", type=float, default=None,
                        help="Boltzmann temperature of the evaluated policy; default = train_temperature (softmax(Q/lambda)), 0 = greedy.")
    parser.add_argument("--game", type=str, default="breakout",
                        choices=["breakout", "freeway", "space_invaders", "asterix", "seaquest"])
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,  # resolved from --game in main()
    )
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--activation", type=str, default="relu", choices=["relu", "elu"],
                        help="Hidden activation of the Q and xi networks.")
    parser.add_argument(
        "--init_q_mode",
        type=str,
        default="orthogonal",
        choices=["random", "zeros", "orthogonal"],
    )
    parser.add_argument(
        "--init_xi_mode",
        type=str,
        default="empirical_vnext_mean",
        choices=["zeros", "empirical_vnext_mean"],
    )
    parser.add_argument("--xi_prefit_steps", type=int, default=2000)
    parser.add_argument("--train_steps", type=int, default=100000)
    parser.add_argument(
        "--eval_every",
        type=int,
        default=1000,
        help="Evaluate every N steps (0 = disable).",
    )
    parser.add_argument("--eval_episodes_online", type=int, default=20)
    parser.add_argument("--xi_steps_per_q", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr_q", type=float, default=3e-4)
    parser.add_argument("--lr_xi", type=float, default=3e-3)
    parser.add_argument(
        "--q_objective_transform", type=str, default="abs", choices=["raw", "abs"]
    )
    parser.add_argument("--reward_scale", type=float, default=1.0)
    parser.add_argument("--grad_clip", type=float, default=10.0)
    parser.add_argument("--param_clip", type=float, default=10.0)
    parser.add_argument(
        "--final_window_frac",
        type=float,
        default=0.2,
        help="Fraction of the tail of the eval curve averaged for the Table 1 cell.",
    )
    parser.add_argument("--torch_num_threads", type=int, default=1)
    parser.add_argument(
        "--output_dir",
        type=str,
        default=default_results_dir("minatar_off_gladius_run"),
    )
    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# §11  Learning curve plot (multi-seed with shaded std)
# ══════════════════════════════════════════════════════════════════════════════


def plot_learning_curve(
    steps: list[int],
    means: np.ndarray,
    stds: np.ndarray,
    bc_baseline: float,
    solved_threshold: float,
    out_path: Path,
    env_name: str = "MinAtar",
    n_seeds: int = 1,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [plot] matplotlib not available — skipping.")
        return

    fig, ax = plt.subplots(figsize=(7, 4))

    color = "tab:red"
    label = f"Off-Gladius (n={n_seeds})" if n_seeds > 1 else "Off-Gladius"
    ax.plot(steps, means, color=color, label=label, linewidth=2)
    ax.fill_between(steps, means - stds, means + stds, color=color, alpha=0.2)

    ax.axhline(
        bc_baseline,
        color="tab:green",
        linestyle="--",
        linewidth=1.5,
        label=f"BC ({bc_baseline:.0f})",
    )
    ax.axhline(
        solved_threshold,
        color="tab:orange",
        linestyle="--",
        linewidth=1.5,
        label=f"Solved Threshold ({solved_threshold:.0f})",
    )

    ax.set_xlabel("Ascent-Descent Iteration")
    ax.set_ylabel("Average Episode Return")
    ax.set_title(env_name)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  [plot] Saved → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# §12  Single-seed training helper
# ══════════════════════════════════════════════════════════════════════════════


def run_single_seed(
    seed: int,
    args,
    trans_s: np.ndarray,
    trans_a: np.ndarray,
    trans_r: np.ndarray,
    trans_s_next: np.ndarray,
    trans_done: np.ndarray,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    n_obs: int,
    n_actions: int,
    success_threshold: float,
    device: torch.device,
) -> tuple[list[tuple[int, float]], dict]:
    """Train one seed; return (learning_curve, value_std_stats)."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    q_net = QNetwork(n_obs, n_actions, args.hidden_dim, args.activation).to(device)
    xi_net = QNetwork(n_obs, n_actions, args.hidden_dim, args.activation).to(device)

    if args.init_q_mode == "zeros":
        with torch.no_grad():
            for p in q_net.parameters():
                nn.init.zeros_(p)
    elif args.init_q_mode == "orthogonal":
        import math

        with torch.no_grad():
            for i, layer in enumerate(q_net.net):
                if isinstance(layer, nn.Linear):
                    is_output = i == len(q_net.net) - 1
                    gain = 0.01 if is_output else math.sqrt(2)
                    nn.init.orthogonal_(layer.weight, gain=gain)
                    nn.init.constant_(layer.bias, 0.0)

    if args.init_xi_mode == "empirical_vnext_mean" and args.xi_prefit_steps > 0:
        prefit_xi_empirical_vnext_mean(
            xi_net=xi_net,
            q_net=q_net,
            trans_s=trans_s,
            trans_a=trans_a,
            trans_s_next=trans_s_next,
            trans_done=trans_done,
            temperature=args.train_temperature,
            steps=args.xi_prefit_steps,
            batch_size=args.batch_size,
            lr=args.lr_xi,
            grad_clip=args.grad_clip,
            device=device,
            seed=seed + 999,
        )

    eval_env = make_minatar(args.game)

    def _eval_callback(step: int) -> float:
        return evaluate_q_policy_rollouts(
            env=eval_env,
            q_net=q_net,
            episodes=args.eval_episodes_online,
            gamma=args.gamma,
            policy_temperature=args.train_temperature if args.eval_temperature is None else args.eval_temperature,
            seed=seed + step,
            device=device,
            obs_mean=obs_mean,
            obs_std=obs_std,
            success_threshold=success_threshold,
        )["mean_episode_reward"]

    # step=0 eval
    curve_init = []
    if args.eval_every > 0:
        r0 = _eval_callback(0)
        curve_init = [(0, float(r0))]

    train_logs = train_off_gladius(
        trans_s=trans_s,
        trans_a=trans_a,
        trans_r=trans_r,
        trans_s_next=trans_s_next,
        trans_done=trans_done,
        q_net=q_net,
        xi_net=xi_net,
        n_actions=n_actions,
        gamma=args.gamma,
        temperature=args.train_temperature,
        lr_q=args.lr_q,
        lr_xi=args.lr_xi,
        steps=args.train_steps,
        xi_steps_per_q=args.xi_steps_per_q,
        batch_size=args.batch_size,
        grad_clip=args.grad_clip,
        param_clip=args.param_clip,
        q_objective_transform=args.q_objective_transform,
        device=device,
        seed=seed + 303,
        eval_every=args.eval_every,
        eval_callback=_eval_callback if args.eval_every > 0 else None,
    )
    eval_env.close()

    value_stats = compute_value_std_stats(
        q_net=q_net,
        trans_s=trans_s,
        temperature=args.train_temperature,
        device=device,
    )

    curve = curve_init + train_logs.get("learning_curve", [])
    return curve, value_stats


# ══════════════════════════════════════════════════════════════════════════════
# §13  Entry point
# ══════════════════════════════════════════════════════════════════════════════


def main() -> None:
    args = parse_args()

    torch.set_num_threads(args.torch_num_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = resolve_results_dir(args.output_dir)
    args.output_dir = str(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  Off-Gladius  —  MinAtar")
    print("=" * 70)
    print(f"  Output : {out_dir}")
    print(
        f"  seeds={args.seeds}  gamma={args.gamma}  train_temp={args.train_temperature}"
    )

    # ── environment info ──────────────────────────────────────────────────────
    env = make_minatar(args.game)
    n_obs = int(env.observation_space.shape[0])  # channels of the (C, 10, 10) frame
    n_actions = int(env.action_space.n)
    success_threshold = float("inf")  # no solved threshold on MinAtar
    env.close()
    print(f"  n_obs={n_obs}  n_actions={n_actions}")

    # ── load dataset ─────────────────────────────────────────────────────────
    if args.dataset_path is None:
        args.dataset_path = str(_REPO_ROOT / "Dataset" / f"D_MinAtar_{args.game}_medium_mixed_1m.npz")
    npz_path = Path(args.dataset_path)
    if not npz_path.is_absolute():
        npz_path = _REPO_ROOT / args.dataset_path
    print(f"\n[1/3] Loading dataset from {npz_path} ...")
    data = np.load(npz_path)
    trans_s = np.ascontiguousarray(data["obs"].transpose(0, 3, 1, 2))  # (N, C, 10, 10) uint8
    trans_a = data["act"].astype(np.int64)
    trans_r = data["rew"].astype(np.float32) * args.reward_scale
    trans_s_next = np.ascontiguousarray(data["obs2"].transpose(0, 3, 1, 2))
    trans_done = data["done"].astype(bool)
    ep_returns = data["episode_returns"]
    print(
        f"      {len(trans_s):,} transitions | {len(ep_returns)} episodes"
        f"  mean_return={ep_returns.mean():.2f}  reward_scale={args.reward_scale}"
    )

    # ── observation normalisation (dataset statistics) ────────────────────────
    # Binary frames are fed as-is; the identity normalisation keeps the shared
    # evaluation code path unchanged.
    obs_mean = np.zeros(trans_s.shape[1:], dtype=np.float32)
    obs_std = np.ones(trans_s.shape[1:], dtype=np.float32)
    print(f"  frames {trans_s.shape[1:]}  (no normalisation)")

    # ── multi-seed training ───────────────────────────────────────────────────
    print(f"\n[2/3] Training {len(args.seeds)} seeds × {args.train_steps} steps ...")
    t0 = time.time()
    all_curves: list[list[tuple[int, float]]] = []
    all_value_stats: list[dict] = []

    for i, seed in enumerate(args.seeds):
        print(f"\n  ── Seed {seed} ({i+1}/{len(args.seeds)}) ──")
        curve, value_stats = run_single_seed(
            seed=seed,
            args=args,
            trans_s=trans_s,
            trans_a=trans_a,
            trans_r=trans_r,
            trans_s_next=trans_s_next,
            trans_done=trans_done,
            obs_mean=obs_mean,
            obs_std=obs_std,
            n_obs=n_obs,
            n_actions=n_actions,
            success_threshold=success_threshold,
            device=device,
        )
        all_curves.append(curve)
        all_value_stats.append(value_stats)
        print(
            f"  Seed {seed} done. final_reward={curve[-1][1]:.2f}"
            f"  std(V)={value_stats['std']:.4f}"
        )

    print(f"\n  All seeds done in {time.time() - t0:.1f}s.")

    # ── aggregate across seeds ────────────────────────────────────────────────
    print(f"\n[3/3] Aggregating and plotting ...")
    steps = [x[0] for x in all_curves[0]]
    matrix = np.array([[x[1] for x in curve] for curve in all_curves])
    agg_means = matrix.mean(axis=0)
    agg_stds = matrix.std(axis=0)

    # ── Exp 1, Table 1 cell: final-window performance ─────────────────────────
    window_start = max(0, int(len(steps) * (1 - args.final_window_frac)))
    per_seed_final = matrix[:, window_start:].mean(axis=1)  # (n_seeds,)
    table1_mean = float(per_seed_final.mean())
    table1_std = float(per_seed_final.std())

    # ── Exp 1, Table 2 cell: std(V) over dataset states, across seeds ──────────
    value_stds = np.array([v["std"] for v in all_value_stats])
    table2_mean = float(value_stds.mean())
    table2_std = float(value_stds.std())

    # ── save learning curves ──────────────────────────────────────────────────
    tag = (
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        f"_bs{args.batch_size}"
        f"_lam{args.train_temperature}"
        f"_rs{args.reward_scale}"
        f"_xi{args.xi_steps_per_q}"
        f"_lrq{args.lr_q}"
        f"_lrxi{args.lr_xi}"
    )

    lc_data = {
        "seeds": args.seeds,
        "steps": steps,
        "means": agg_means.tolist(),
        "stds": agg_stds.tolist(),
        "all_curves": [[list(x) for x in c] for c in all_curves],
    }
    with (out_dir / f"learning_curve_{tag}.json").open("w") as fh:
        json.dump(lc_data, fh)

    np.savez(
        out_dir / f"learning_curve_{tag}.npz",
        steps=np.array(steps),
        means=agg_means,
        stds=agg_stds,
        all_curves=matrix,
        seeds=np.array(args.seeds),
    )

    plot_learning_curve(
        steps=steps,
        means=agg_means,
        stds=agg_stds,
        bc_baseline=float(ep_returns.mean()),
        solved_threshold=success_threshold,
        out_path=out_dir / f"learning_curve_{tag}.png",
        env_name=f"MinAtar/{args.game}",
        n_seeds=len(args.seeds),
    )

    # ── save summary ──────────────────────────────────────────────────────────
    results = {
        "algorithm": "off_gladius",
        "env": f"MinAtar/{args.game}",
        "noise_p": 0.0,  # transition-noise sweep (Exp 1 Table 1) not wired in yet
        "seeds": args.seeds,
        "gamma": float(args.gamma),
        "train_temperature": float(args.train_temperature),
        "reward_scale": float(args.reward_scale),
        "network_shape": f"{n_obs}->{args.hidden_dim}->{args.hidden_dim}->{n_actions}",
        "init_q_mode": args.init_q_mode,
        "init_xi_mode": args.init_xi_mode,
        "xi_prefit_steps": int(args.xi_prefit_steps),
        "dataset_path": str(npz_path),
        "dataset_mean_return": float(ep_returns.mean()),
        "train_steps": int(args.train_steps),
        "xi_steps_per_q": int(args.xi_steps_per_q),
        "batch_size": int(args.batch_size),
        "lr_q": float(args.lr_q),
        "lr_xi": float(args.lr_xi),
        "q_objective_transform": args.q_objective_transform,
        "grad_clip": float(args.grad_clip),
        "param_clip": float(args.param_clip),
        "final_mean_reward": float(agg_means[-1]),
        "final_std_reward": float(agg_stds[-1]),
        "table1_final_reward_mean": table1_mean,
        "table1_final_reward_std": table1_std,
        "table1_window_frac": float(args.final_window_frac),
        "table2_value_std_mean": table2_mean,
        "table2_value_std_std": table2_std,
    }

    write_setup_documentation(out_dir=out_dir, args=args)
    with (out_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(to_python_types(results), fh, indent=2)

    print(f"\nResults saved to {out_dir}/")
    print(f"  summary.json  learning_curve_{tag}.{{png,json,npz}}")
    print(f"  final mean={agg_means[-1]:.2f} ± {agg_stds[-1]:.2f}")
    print(
        f"\nTable 1 cell (Off-GLADIUS, p=0.0): "
        f"{table1_mean:.2f} ± {table1_std:.2f}  "
        f"(n={len(args.seeds)} seeds, last {args.final_window_frac*100:.0f}% of eval points)"
    )
    print(
        f"Table 2 cell (Off-GLADIUS, p=0.0): "
        f"std(V)={table2_mean:.4f} ± {table2_std:.4f}  (n={len(args.seeds)} seeds)"
    )


if __name__ == "__main__":
    main()
