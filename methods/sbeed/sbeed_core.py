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
from torch.distributions import Categorical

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


def _init_mlp(net: nn.Sequential, output_gain: float):
    linears = [m for m in net if isinstance(m, nn.Linear)]
    for i, m in enumerate(linears):
        gain = output_gain if i == len(linears) - 1 else math.sqrt(2)
        nn.init.orthogonal_(m.weight, gain=gain)
        nn.init.constant_(m.bias, 0.0)


class VNetwork(nn.Module):

    def __init__(self, obs_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        _init_mlp(self.net, output_gain=1.0)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s).squeeze(-1)


class QShapedNetwork(nn.Module):

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128, output_gain: float = 0.01):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )
        _init_mlp(self.net, output_gain=output_gain)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


class Policy(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128, logit_clip: float = 10.0):
        super().__init__()
        self.backbone = QShapedNetwork(obs_dim, n_actions, hidden_dim, output_gain=0.01)
        self.logit_clip = logit_clip

    def logits(self, s: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.backbone(s), -self.logit_clip, self.logit_clip)

    def dist(self, s: torch.Tensor) -> Categorical:
        return Categorical(logits=self.logits(s))

    def log_prob(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.dist(s).log_prob(a)

    def act_greedy(self, s: torch.Tensor) -> torch.Tensor:
        return torch.argmax(self.logits(s), dim=-1)


@dataclass
class SbeedHyperparams:
    gamma: float
    lam: float
    eta: float
    hidden_dim: int
    lr_v: float
    lr_pi: float
    lr_rho: float
    train_steps: int
    rho_steps_per_update: int
    batch_size: int
    grad_clip: float
    param_clip: float


    rho_prefit_steps: int = 0


def train_sbeed(
    trans_s: np.ndarray,
    trans_a: np.ndarray,
    trans_r: np.ndarray,
    trans_s_next: np.ndarray,
    trans_done: np.ndarray,
    v_net: VNetwork,
    pi_net: Policy,
    rho_net: QShapedNetwork,
    n_actions: int,
    hp: SbeedHyperparams,
    device: torch.device,
    seed: int,
    eval_every: int = 0,
    eval_callback=None,
) -> dict:
    n_trans = len(trans_s)
    rng = np.random.default_rng(seed)

    opt_v = torch.optim.Adam(v_net.parameters(), lr=hp.lr_v)
    opt_pi = torch.optim.Adam(pi_net.parameters(), lr=hp.lr_pi)
    opt_rho = torch.optim.Adam(rho_net.parameters(), lr=hp.lr_rho)
    sched_v = torch.optim.lr_scheduler.CosineAnnealingLR(opt_v, T_max=hp.train_steps, eta_min=hp.lr_v / 10)
    sched_pi = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pi, T_max=hp.train_steps, eta_min=hp.lr_pi / 10)

    learning_curve: list[tuple[int, float]] = []
    last_loss_v = last_loss_pi = last_loss_rho = float("nan")

    def _sample(idx):
        s = torch.tensor(trans_s[idx], dtype=torch.float32, device=device)
        a = torch.tensor(trans_a[idx], dtype=torch.long, device=device)
        r = torch.tensor(trans_r[idx], dtype=torch.float32, device=device)
        sn = torch.tensor(trans_s_next[idx], dtype=torch.float32, device=device)
        done = torch.tensor(trans_done[idx], dtype=torch.float32, device=device)
        return s, a, r, sn, done

    def _rho_step():
        idx = rng.integers(0, n_trans, size=hp.batch_size)
        s, a, r, sn, done = _sample(idx)
        with torch.no_grad():
            logp_old = pi_net.log_prob(s, a)
            v_next = v_net(sn)
            delta_target = r - hp.lam * logp_old + hp.gamma * (1.0 - done) * v_next
        rho_pred = rho_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss_rho = F.mse_loss(rho_pred, delta_target)
        opt_rho.zero_grad()
        loss_rho.backward()
        nn.utils.clip_grad_norm_(rho_net.parameters(), hp.grad_clip)
        opt_rho.step()
        with torch.no_grad():
            for p in rho_net.parameters():
                p.clamp_(-hp.param_clip, hp.param_clip)
        return float(loss_rho.item())


    if hp.rho_prefit_steps > 0:
        for k in range(1, hp.rho_prefit_steps + 1):
            last_loss_rho = _rho_step()
            if k % 1000 == 0 or k == hp.rho_prefit_steps:
                print(f"  [rho prefit] {k}/{hp.rho_prefit_steps}  loss_rho={last_loss_rho:.4f}")

    for step in range(1, hp.train_steps + 1):


        for _ in range(hp.rho_steps_per_update):
            idx = rng.integers(0, n_trans, size=hp.batch_size)
            s, a, r, sn, done = _sample(idx)
            with torch.no_grad():
                logp_old = pi_net.log_prob(s, a)
                v_next = v_net(sn)
                delta_target = r - hp.lam * logp_old + hp.gamma * (1.0 - done) * v_next

            rho_pred = rho_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
            loss_rho = F.mse_loss(rho_pred, delta_target)

            opt_rho.zero_grad()
            loss_rho.backward()
            nn.utils.clip_grad_norm_(rho_net.parameters(), hp.grad_clip)
            opt_rho.step()
            with torch.no_grad():
                for p in rho_net.parameters():
                    p.clamp_(-hp.param_clip, hp.param_clip)
            last_loss_rho = float(loss_rho.item())


        idx = rng.integers(0, n_trans, size=hp.batch_size)
        s, a, r, sn, done = _sample(idx)
        with torch.no_grad():
            logp_old = pi_net.log_prob(s, a)
            rho_pred = rho_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        v_next = v_net(sn)
        delta = r - hp.lam * logp_old + hp.gamma * (1.0 - done) * v_next
        v_s = v_net(s)

        loss_v = ((delta - v_s) ** 2).mean() - hp.eta * ((delta - rho_pred) ** 2).mean()

        opt_v.zero_grad()
        loss_v.backward()
        nn.utils.clip_grad_norm_(v_net.parameters(), hp.grad_clip)
        opt_v.step()
        with torch.no_grad():
            for p in v_net.parameters():
                p.clamp_(-hp.param_clip, hp.param_clip)
        last_loss_v = float(loss_v.item())


        with torch.no_grad():
            v_next2 = v_net(sn)
            delta2 = r - hp.lam * logp_old + hp.gamma * (1.0 - done) * v_next2
            v_s2 = v_net(s)
            adv = (1.0 - hp.eta) * delta2 + hp.eta * rho_pred - v_s2
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        logp_new = pi_net.log_prob(s, a)
        loss_pi = -2.0 * hp.lam * (adv * logp_new).mean()

        opt_pi.zero_grad()
        loss_pi.backward()
        nn.utils.clip_grad_norm_(pi_net.parameters(), hp.grad_clip)
        opt_pi.step()
        last_loss_pi = float(loss_pi.item())

        sched_v.step()
        sched_pi.step()

        if step % 500 == 0 or step == 1:
            print(
                f"  step {step:6d}/{hp.train_steps}"
                f"  loss_v={last_loss_v:+.4f}"
                f"  loss_pi={last_loss_pi:+.4f}"
                f"  loss_rho={last_loss_rho:.4f}"
            )

        if eval_every > 0 and eval_callback is not None and step % eval_every == 0:
            r_eval = eval_callback(step)
            learning_curve.append((int(step), float(r_eval)))
            print(f"  [eval] step={step}  mean_reward={r_eval:.2f}")

    return {
        "learning_curve": learning_curve,
        "final_loss_v": last_loss_v,
        "final_loss_pi": last_loss_pi,
        "final_loss_rho": last_loss_rho,
    }


def evaluate_policy_rollouts(
    env,
    pi_net: Policy,
    episodes: int,
    seed: int,
    device: torch.device,
    obs_mean: np.ndarray | None = None,
    obs_std: np.ndarray | None = None,
) -> float:
    pi_net.eval()
    ep_rewards = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total_r = False, 0.0
        while not done:
            o = (obs - obs_mean) / obs_std if obs_mean is not None else obs
            with torch.no_grad():
                a = pi_net.act_greedy(
                    torch.tensor(o[None], dtype=torch.float32, device=device)
                ).item()
            obs, r, term, trunc, _ = env.step(a)
            done = term or trunc
            total_r += float(r)
        ep_rewards.append(total_r)
    pi_net.train()
    return float(np.mean(ep_rewards))


def plot_learning_curve(
    steps: list[int],
    means: np.ndarray,
    stds: np.ndarray,
    bc_baseline: float,
    solved_threshold: float,
    out_path: Path,
    env_name: str,
    n_seeds: int = 1,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    color = "tab:blue"
    label = f"SBEED (n={n_seeds})" if n_seeds > 1 else "SBEED"
    ax.plot(steps, means, color=color, label=label, linewidth=2)
    ax.fill_between(steps, means - stds, means + stds, color=color, alpha=0.2)
    ax.axhline(bc_baseline, color="tab:green", linestyle="--", linewidth=1.5, label=f"Dataset Mean Return ({bc_baseline:.0f})")
    ax.axhline(solved_threshold, color="tab:orange", linestyle="--", linewidth=1.5, label=f"Solved Threshold ({solved_threshold:.0f})")
    ax.set_xlabel("Ascent-Gradient Iteration")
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
    hp: SbeedHyperparams,
    trans_s: np.ndarray,
    trans_a: np.ndarray,
    trans_r: np.ndarray,
    trans_s_next: np.ndarray,
    trans_done: np.ndarray,
    n_obs: int,
    n_actions: int,
    device: torch.device,
    eval_every: int,
    eval_episodes: int,
    obs_mean: np.ndarray | None,
    obs_std: np.ndarray | None,
) -> list[tuple[int, float]]:
    np.random.seed(seed)
    torch.manual_seed(seed)

    v_net = VNetwork(n_obs, hp.hidden_dim).to(device)
    pi_net = Policy(n_obs, n_actions, hp.hidden_dim).to(device)
    rho_net = QShapedNetwork(n_obs, n_actions, hp.hidden_dim, output_gain=1.0).to(device)

    eval_env = gym.make(env_id)

    def _eval_callback(step: int) -> float:
        return evaluate_policy_rollouts(
            env=eval_env,
            pi_net=pi_net,
            episodes=eval_episodes,
            seed=seed + step,
            device=device,
            obs_mean=obs_mean,
            obs_std=obs_std,
        )

    curve_init = []
    if eval_every > 0:
        curve_init = [(0, float(_eval_callback(0)))]

    train_logs = train_sbeed(
        trans_s=trans_s,
        trans_a=trans_a,
        trans_r=trans_r,
        trans_s_next=trans_s_next,
        trans_done=trans_done,
        v_net=v_net,
        pi_net=pi_net,
        rho_net=rho_net,
        n_actions=n_actions,
        hp=hp,
        device=device,
        seed=seed + 303,
        eval_every=eval_every,
        eval_callback=_eval_callback if eval_every > 0 else None,
    )
    eval_env.close()
    return curve_init + train_logs["learning_curve"]


def run_sbeed_experiment(
    env_id: str,
    env_name: str,
    dataset_path: Path,
    success_threshold: float,
    hp: SbeedHyperparams,
    seeds: list[int],
    eval_every: int,
    eval_episodes: int,
    normalize_obs: bool,
    output_dir: Path,
    final_window_frac: float = 0.2,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = resolve_results_dir(str(output_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"  SBEED  —  {env_name}")
    print("=" * 70)
    print(f"  Output : {out_dir}")
    print(f"  seeds={seeds}  gamma={hp.gamma}  lambda={hp.lam}  eta={hp.eta}  device={device}")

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

    obs_mean = obs_std = None
    if normalize_obs:
        obs_mean = trans_s.mean(axis=0)
        obs_std = trans_s.std(axis=0).clip(min=1e-8)
        trans_s = (trans_s - obs_mean) / obs_std
        trans_s_next = (trans_s_next - obs_mean) / obs_std
        print(f"  obs_mean={obs_mean.round(3)}  obs_std={obs_std.round(3)}")

    print(f"\n[2/3] Training {len(seeds)} seeds x {hp.train_steps} steps ...")
    t0 = time.time()
    all_curves = []
    for i, seed in enumerate(seeds):
        print(f"\n  -- Seed {seed} ({i+1}/{len(seeds)}) --")
        curve = run_single_seed(
            seed=seed,
            env_id=env_id,
            hp=hp,
            trans_s=trans_s,
            trans_a=trans_a,
            trans_r=trans_r,
            trans_s_next=trans_s_next,
            trans_done=trans_done,
            n_obs=n_obs,
            n_actions=n_actions,
            device=device,
            eval_every=eval_every,
            eval_episodes=eval_episodes,
            obs_mean=obs_mean,
            obs_std=obs_std,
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

    tag = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_bs{hp.batch_size}_lam{hp.lam}_eta{hp.eta}"

    with (out_dir / f"learning_curve_{tag}.json").open("w") as fh:
        json.dump(
            {
                "seeds": seeds,
                "steps": steps,
                "means": agg_means.tolist(),
                "stds": agg_stds.tolist(),
                "all_curves": [[list(x) for x in c] for c in all_curves],
            },
            fh,
        )

    np.savez(
        out_dir / f"learning_curve_{tag}.npz",
        steps=np.array(steps),
        means=agg_means,
        stds=agg_stds,
        all_curves=matrix,
        seeds=np.array(seeds),
    )

    plot_learning_curve(
        steps=steps,
        means=agg_means,
        stds=agg_stds,
        bc_baseline=float(ep_returns.mean()),
        solved_threshold=success_threshold,
        out_path=out_dir / f"learning_curve_{tag}.png",
        env_name=env_name,
        n_seeds=len(seeds),
    )

    results = {
        "algorithm": "sbeed",
        "env": env_name,
        "seeds": seeds,
        "gamma": float(hp.gamma),
        "lam": float(hp.lam),
        "eta": float(hp.eta),
        "hidden_dim": int(hp.hidden_dim),
        "dataset_path": str(dataset_path),
        "dataset_mean_return": float(ep_returns.mean()),
        "success_threshold": float(success_threshold),
        "train_steps": int(hp.train_steps),
        "rho_steps_per_update": int(hp.rho_steps_per_update),
        "rho_prefit_steps": int(hp.rho_prefit_steps),
        "batch_size": int(hp.batch_size),
        "lr_v": float(hp.lr_v),
        "lr_pi": float(hp.lr_pi),
        "lr_rho": float(hp.lr_rho),
        "grad_clip": float(hp.grad_clip),
        "param_clip": float(hp.param_clip),
        "normalize_obs": bool(normalize_obs),
        "final_mean_reward": float(agg_means[-1]),
        "final_std_reward": float(agg_stds[-1]),
        "table1_final_reward_mean": table1_mean,
        "table1_final_reward_std": table1_std,
        "table1_window_frac": float(final_window_frac),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(to_python_types(results), fh, indent=2)

    print(f"\nResults saved to {out_dir}/")
    print(f"  final mean={agg_means[-1]:.2f} +/- {agg_stds[-1]:.2f}")
    print(f"  Table-1 cell: {table1_mean:.2f} +/- {table1_std:.2f}  (n={len(seeds)} seeds)")
