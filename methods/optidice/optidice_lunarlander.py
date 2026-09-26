from __future__ import annotations


import argparse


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

_REPO_ROOT = Path(__file__).resolve().parents[2]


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


def build_init_states(trans_s: np.ndarray, trans_done: np.ndarray) -> np.ndarray:
    mask = np.zeros(len(trans_s), dtype=bool)
    mask[0] = True
    mask[1:] = trans_done[:-1]
    return trans_s[mask]


def _init_mlp(net: nn.Sequential, output_gain: float):
    linears = [m for m in net if isinstance(m, nn.Linear)]
    for i, m in enumerate(linears):
        gain = output_gain if i == len(linears) - 1 else math.sqrt(2)
        nn.init.orthogonal_(m.weight, gain=gain)
        nn.init.constant_(m.bias, 0.0)


class NuNetwork(nn.Module):

    def __init__(self, obs_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        _init_mlp(self.net, output_gain=1.0)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s).squeeze(-1)


class PhiNetwork(nn.Module):

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )
        _init_mlp(self.net, output_gain=1.0)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


def w_star(e: torch.Tensor, alpha: float) -> torch.Tensor:
    return F.relu(e / alpha + 1.0)


def f_chi2(w: torch.Tensor) -> torch.Tensor:
    return 0.5 * (w - 1.0) ** 2


@dataclass
class OptiDiceHyperparams:
    gamma: float
    alpha: float
    hidden_dim: int
    lr_nu: float
    lr_phi: float
    train_steps: int
    batch_size: int
    grad_clip: float
    param_clip: float


def train_optidice(
    trans_s: np.ndarray,
    trans_a: np.ndarray,
    trans_r: np.ndarray,
    trans_s_next: np.ndarray,
    trans_done: np.ndarray,
    init_states: np.ndarray,
    nu_net: NuNetwork,
    phi_net: PhiNetwork,
    hp: OptiDiceHyperparams,
    device: torch.device,
    seed: int,
    eval_every: int = 0,
    eval_callback=None,
) -> dict:
    n_trans = len(trans_s)
    n_init = len(init_states)
    rng = np.random.default_rng(seed)

    opt_nu = torch.optim.Adam(nu_net.parameters(), lr=hp.lr_nu)
    opt_phi = torch.optim.Adam(phi_net.parameters(), lr=hp.lr_phi)
    sched_nu = torch.optim.lr_scheduler.CosineAnnealingLR(opt_nu, T_max=hp.train_steps, eta_min=hp.lr_nu / 10)
    sched_phi = torch.optim.lr_scheduler.CosineAnnealingLR(opt_phi, T_max=hp.train_steps, eta_min=hp.lr_phi / 10)

    learning_curve: list[tuple[int, float]] = []
    last_loss_nu = last_loss_phi = float("nan")

    def _sample(idx):
        s = torch.tensor(trans_s[idx], dtype=torch.float32, device=device)
        a = torch.tensor(trans_a[idx], dtype=torch.long, device=device)
        r = torch.tensor(trans_r[idx], dtype=torch.float32, device=device)
        sn = torch.tensor(trans_s_next[idx], dtype=torch.float32, device=device)
        done = torch.tensor(trans_done[idx], dtype=torch.float32, device=device)
        return s, a, r, sn, done

    for step in range(1, hp.train_steps + 1):
        idx = rng.integers(0, n_trans, size=hp.batch_size)
        s, a, r, sn, done = _sample(idx)
        init_idx = rng.integers(0, n_init, size=hp.batch_size)
        s0 = torch.tensor(init_states[init_idx], dtype=torch.float32, device=device)


        nu_s = nu_net(s)
        nu_sn = nu_net(sn)
        nu_sn = torch.where(done.bool(), torch.zeros_like(nu_sn), nu_sn)
        e_hat = r + hp.gamma * nu_sn - nu_s
        w_hat = w_star(e_hat, hp.alpha)

        nu_s0 = nu_net(s0)
        loss_nu = (1.0 - hp.gamma) * nu_s0.mean() + (
            -hp.alpha * f_chi2(w_hat) + w_hat * e_hat
        ).mean()

        opt_nu.zero_grad()
        loss_nu.backward()
        nn.utils.clip_grad_norm_(nu_net.parameters(), hp.grad_clip)
        opt_nu.step()
        with torch.no_grad():
            for p in nu_net.parameters():
                p.clamp_(-hp.param_clip, hp.param_clip)
        last_loss_nu = float(loss_nu.item())


        with torch.no_grad():
            target = e_hat.detach()
        phi_pred = phi_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss_phi = F.mse_loss(phi_pred, target)

        opt_phi.zero_grad()
        loss_phi.backward()
        nn.utils.clip_grad_norm_(phi_net.parameters(), hp.grad_clip)
        opt_phi.step()
        with torch.no_grad():
            for p in phi_net.parameters():
                p.clamp_(-hp.param_clip, hp.param_clip)
        last_loss_phi = float(loss_phi.item())

        sched_nu.step()
        sched_phi.step()

        if step % 500 == 0 or step == 1:
            print(f"  step {step:6d}/{hp.train_steps}  loss_nu={last_loss_nu:+.4f}  loss_phi={last_loss_phi:.4f}")

        if eval_every > 0 and eval_callback is not None and step % eval_every == 0:
            r_eval = eval_callback(step)
            learning_curve.append((int(step), float(r_eval)))
            print(f"  [eval] step={step}  mean_reward={r_eval:.2f}")

    return {"learning_curve": learning_curve, "final_loss_nu": last_loss_nu, "final_loss_phi": last_loss_phi}


def select_action_from_w(w_values: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    if temperature <= 0.0:
        return int(np.argmax(w_values))
    w = w_values.astype(np.float64) / temperature
    w = w - w.max()
    e = np.exp(w)
    probs = e / e.sum()
    return int(rng.choice(len(probs), p=probs))


def evaluate_policy_rollouts(
    env,
    phi_net: PhiNetwork,
    alpha: float,
    episodes: int,
    temperature: float,
    seed: int,
    device: torch.device,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
) -> float:
    phi_net.eval()
    rng = np.random.default_rng(seed)
    ep_rewards = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total_r = False, 0.0
        while not done:
            obs_norm = (obs - obs_mean) / obs_std
            with torch.no_grad():
                phi_vals = phi_net(torch.tensor(obs_norm[None], dtype=torch.float32, device=device)).cpu().numpy()[0]
            w_vals = np.maximum(0.0, phi_vals / alpha + 1.0)
            action = select_action_from_w(w_vals, temperature, rng)
            obs, r, term, trunc, _ = env.step(action)
            done = term or trunc
            total_r += float(r)
        ep_rewards.append(total_r)
    phi_net.train()
    return float(np.mean(ep_rewards))


def plot_learning_curve(steps, means, stds, bc_baseline, solved_threshold, out_path, env_name, n_seeds=1):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    color = "tab:purple"
    label = f"OptiDICE (n={n_seeds})" if n_seeds > 1 else "OptiDICE"
    ax.plot(steps, means, color=color, label=label, linewidth=2)
    ax.fill_between(steps, means - stds, means + stds, color=color, alpha=0.2)
    ax.axhline(bc_baseline, color="tab:green", linestyle="--", linewidth=1.5, label=f"Dataset Mean Return ({bc_baseline:.0f})")
    ax.axhline(solved_threshold, color="tab:orange", linestyle="--", linewidth=1.5, label=f"Solved Threshold ({solved_threshold:.0f})")
    ax.set_xlabel("Ascent-Descent Iteration")
    ax.set_ylabel("Average Episode Return")
    ax.set_title(env_name)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  [plot] Saved -> {out_path}")


def run_single_seed(
    seed: int,
    env_id: str,
    hp: OptiDiceHyperparams,
    trans_s, trans_a, trans_r, trans_s_next, trans_done, init_states,
    n_obs: int, n_actions: int, device: torch.device,
    eval_every: int, eval_episodes: int, eval_temperature: float,
    obs_mean: np.ndarray, obs_std: np.ndarray,
) -> list[tuple[int, float]]:
    np.random.seed(seed)
    torch.manual_seed(seed)

    nu_net = NuNetwork(n_obs, hp.hidden_dim).to(device)
    phi_net = PhiNetwork(n_obs, n_actions, hp.hidden_dim).to(device)

    eval_env = gym.make(env_id)

    def _eval_callback(step: int) -> float:
        return evaluate_policy_rollouts(
            env=eval_env, phi_net=phi_net, alpha=hp.alpha, episodes=eval_episodes,
            temperature=eval_temperature, seed=seed + step, device=device,
            obs_mean=obs_mean, obs_std=obs_std,
        )

    curve_init = []
    if eval_every > 0:
        curve_init = [(0, float(_eval_callback(0)))]

    train_logs = train_optidice(
        trans_s=trans_s, trans_a=trans_a, trans_r=trans_r, trans_s_next=trans_s_next,
        trans_done=trans_done, init_states=init_states, nu_net=nu_net, phi_net=phi_net,
        hp=hp, device=device, seed=seed + 303,
        eval_every=eval_every, eval_callback=_eval_callback if eval_every > 0 else None,
    )
    eval_env.close()
    return curve_init + train_logs["learning_curve"]


def run_optidice_experiment(
    env_id: str,
    env_name: str,
    dataset_path: Path,
    success_threshold: float,
    hp: OptiDiceHyperparams,
    seeds: list[int],
    eval_every: int,
    eval_episodes: int,
    eval_temperature: float,
    output_dir: Path,
    final_window_frac: float = 0.2,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = resolve_results_dir(str(output_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"  OptiDICE (closed-form)  —  {env_name}")
    print("=" * 70)
    print(f"  Output : {out_dir}")
    print(f"  seeds={seeds}  gamma={hp.gamma}  alpha={hp.alpha}  device={device}")

    env = gym.make(env_id)
    n_obs = int(env.observation_space.shape[0])
    n_actions = int(env.action_space.n)
    env.close()
    print(f"  n_obs={n_obs}  n_actions={n_actions}")

    print(f"\n[1/3] Loading dataset from {dataset_path} ...")
    data = np.load(dataset_path)
    trans_s = data["obs"].astype(np.float32)
    trans_a = data["act"].astype(np.int64)
    trans_r = data["rew"].astype(np.float32)
    trans_s_next = data["obs2"].astype(np.float32)
    trans_done = data["done"].astype(bool)
    ep_returns = data["episode_returns"]
    print(f"      {len(trans_s):,} transitions | {len(ep_returns)} episodes  mean_return={ep_returns.mean():.2f}")

    obs_mean = trans_s.mean(axis=0)
    obs_std = trans_s.std(axis=0).clip(min=1e-8)
    trans_s = (trans_s - obs_mean) / obs_std
    trans_s_next = (trans_s_next - obs_mean) / obs_std
    print(f"  obs_mean={obs_mean.round(3)}  obs_std={obs_std.round(3)}")

    init_states = build_init_states(trans_s, trans_done)
    print(f"  initial states: {len(init_states):,}")

    print(f"\n[2/3] Training {len(seeds)} seeds x {hp.train_steps} steps ...")
    t0 = time.time()
    all_curves = []
    for i, seed in enumerate(seeds):
        print(f"\n  -- Seed {seed} ({i+1}/{len(seeds)}) --")
        curve = run_single_seed(
            seed=seed, env_id=env_id, hp=hp,
            trans_s=trans_s, trans_a=trans_a, trans_r=trans_r, trans_s_next=trans_s_next,
            trans_done=trans_done, init_states=init_states, n_obs=n_obs, n_actions=n_actions,
            device=device, eval_every=eval_every, eval_episodes=eval_episodes,
            eval_temperature=eval_temperature, obs_mean=obs_mean, obs_std=obs_std,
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

    tag = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_bs{hp.batch_size}_alpha{hp.alpha}"

    with (out_dir / f"learning_curve_{tag}.json").open("w") as fh:
        json.dump(
            {"seeds": seeds, "steps": steps, "means": agg_means.tolist(), "stds": agg_stds.tolist(),
             "all_curves": [[list(x) for x in c] for c in all_curves]},
            fh,
        )

    np.savez(
        out_dir / f"learning_curve_{tag}.npz",
        steps=np.array(steps), means=agg_means, stds=agg_stds, all_curves=matrix, seeds=np.array(seeds),
    )

    plot_learning_curve(
        steps=steps, means=agg_means, stds=agg_stds, bc_baseline=float(ep_returns.mean()),
        solved_threshold=success_threshold, out_path=out_dir / f"learning_curve_{tag}.png",
        env_name=env_name, n_seeds=len(seeds),
    )

    results = {
        "algorithm": "optidice_closed_form",
        "env": env_name, "seeds": seeds, "gamma": float(hp.gamma), "alpha": float(hp.alpha),
        "hidden_dim": int(hp.hidden_dim), "dataset_path": str(dataset_path),
        "dataset_mean_return": float(ep_returns.mean()), "success_threshold": float(success_threshold),
        "train_steps": int(hp.train_steps), "batch_size": int(hp.batch_size),
        "lr_nu": float(hp.lr_nu), "lr_phi": float(hp.lr_phi),
        "grad_clip": float(hp.grad_clip), "param_clip": float(hp.param_clip),
        "final_mean_reward": float(agg_means[-1]), "final_std_reward": float(agg_stds[-1]),
        "table1_final_reward_mean": table1_mean, "table1_final_reward_std": table1_std,
        "table1_window_frac": float(final_window_frac),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(to_python_types(results), fh, indent=2)

    print(f"\nResults saved to {out_dir}/")
    print(f"  final mean={agg_means[-1]:.2f} +/- {agg_stds[-1]:.2f}")
    print(f"  Table-1 cell: {table1_mean:.2f} +/- {table1_std:.2f}  (n={len(seeds)} seeds)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OptiDICE (closed-form) for LunarLander-v3.")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--dataset_path", type=str, default=str(_REPO_ROOT / "Dataset" / "D_LunarLander_medium_mixed_1m.npz"))
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--train_steps", type=int, default=50000)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--eval_episodes", type=int, default=20)
    p.add_argument("--eval_temperature", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--lr_nu", type=float, default=3e-4)
    p.add_argument("--lr_phi", type=float, default=3e-3)
    p.add_argument("--grad_clip", type=float, default=10.0)
    p.add_argument("--param_clip", type=float, default=200.0)
    p.add_argument("--output_dir", type=str, default=default_results_dir("lunarlander_optidice_run"))
    return p.parse_args()


def main():
    args = parse_args()
    hp = OptiDiceHyperparams(
        gamma=args.gamma, alpha=args.alpha, hidden_dim=args.hidden_dim,
        lr_nu=args.lr_nu, lr_phi=args.lr_phi, train_steps=args.train_steps,
        batch_size=args.batch_size, grad_clip=args.grad_clip, param_clip=args.param_clip,
    )
    run_optidice_experiment(
        env_id="LunarLander-v3", env_name="LunarLander-v3", dataset_path=Path(args.dataset_path),
        success_threshold=200.0, hp=hp, seeds=args.seeds, eval_every=args.eval_every,
        eval_episodes=args.eval_episodes, eval_temperature=args.eval_temperature,
        output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
