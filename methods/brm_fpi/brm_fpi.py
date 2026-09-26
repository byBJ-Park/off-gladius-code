from __future__ import annotations

import argparse
import copy
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HERE = Path(__file__).resolve().parent


class QNetwork(nn.Module):

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LinearQ(nn.Module):

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Linear(obs_dim, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def orthogonal_init_(net: nn.Module) -> None:
    layers = [m for m in net.modules() if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for i, layer in enumerate(layers):
            is_output = i == len(layers) - 1
            nn.init.orthogonal_(layer.weight, gain=0.01 if is_output else math.sqrt(2))
            nn.init.constant_(layer.bias, 0.0)


ENV_CONFIGS = {
    "CartPole-v1": dict(
        dataset="D_CartPole_medium_mixed_1m.npz", success_threshold=475.0,
        hidden_dim=128, batch_size=1024, lr_q=3e-4, lr_h=3e-3,
        outer_rounds=20, inner_steps=1000, h_steps_per_q=10,
    ),
    "Acrobot-v1": dict(
        dataset="D_Acrobot_medium_mixed_1m.npz", success_threshold=-100.0,
        hidden_dim=128, batch_size=1024, lr_q=3e-4, lr_h=3e-4,
        outer_rounds=20, inner_steps=1500, h_steps_per_q=5,
    ),
    "LunarLander-v3": dict(
        dataset="D_LunarLander_medium_mixed_1m.npz", success_threshold=200.0,
        hidden_dim=128, batch_size=1024, lr_q=3e-4, lr_h=3e-3,
        outer_rounds=25, inner_steps=2000, h_steps_per_q=10,
    ),
}


def train_brm_fpi(
    trans_s, trans_a, trans_r, trans_s_next, trans_done,
    q_net: QNetwork, h_net: QNetwork,
    gamma, lr_q, lr_h,
    outer_rounds, inner_steps, h_steps_per_q, batch_size,
    grad_clip, param_clip, device, seed,
    eval_every, eval_callback,
) -> dict:
    n = len(trans_s)
    rng = np.random.default_rng(seed)
    opt_q = torch.optim.Adam(q_net.parameters(), lr=lr_q)
    opt_h = torch.optim.Adam(h_net.parameters(), lr=lr_h)

    total_q_steps = outer_rounds * inner_steps
    sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=total_q_steps, eta_min=lr_q / 10)
    sched_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=total_q_steps, eta_min=lr_h / 10)

    learning_curve: list[tuple[int, float]] = []
    global_step = 0
    last_td = last_hloss = float("nan")

    def sample_batch():
        idx = rng.integers(0, n, size=batch_size)
        s = torch.tensor(trans_s[idx], dtype=torch.float32, device=device)
        a = torch.tensor(trans_a[idx], dtype=torch.long, device=device)
        r = torch.tensor(trans_r[idx], dtype=torch.float32, device=device)
        sn = torch.tensor(trans_s_next[idx], dtype=torch.float32, device=device)
        done = torch.tensor(trans_done[idx], dtype=torch.bool, device=device)
        return s, a, r, sn, done

    for k in range(outer_rounds):

        q_policy = copy.deepcopy(q_net).to(device)
        q_policy.eval()
        for p in q_policy.parameters():
            p.requires_grad_(False)

        def next_greedy_value():
            with torch.no_grad():
                a_star = q_policy(sn_b).argmax(dim=-1)
            q_next = q_net(sn_b).gather(1, a_star.unsqueeze(1)).squeeze(1)
            return torch.where(done_b, torch.zeros_like(q_next), q_next)

        for _ in range(inner_steps):

            for _ in range(h_steps_per_q):
                s_b, a_b, r_b, sn_b, done_b = sample_batch()
                with torch.no_grad():
                    a_star = q_policy(sn_b).argmax(dim=-1)
                    q_next = q_net(sn_b).gather(1, a_star.unsqueeze(1)).squeeze(1)
                    q_next = torch.where(done_b, torch.zeros_like(q_next), q_next)
                    y = r_b + gamma * q_next
                h_sa = h_net(s_b).gather(1, a_b.unsqueeze(1)).squeeze(1)
                h_loss = F.mse_loss(h_sa, y)
                opt_h.zero_grad()
                h_loss.backward()
                torch.nn.utils.clip_grad_norm_(h_net.parameters(), grad_clip)
                opt_h.step()
                with torch.no_grad():
                    for p in h_net.parameters():
                        p.clamp_(-param_clip, param_clip)
                last_hloss = float(h_loss.item())


            s_b, a_b, r_b, sn_b, done_b = sample_batch()
            q_sa = q_net(s_b).gather(1, a_b.unsqueeze(1)).squeeze(1)
            y = r_b + gamma * next_greedy_value()
            with torch.no_grad():
                h_sa = h_net(s_b).gather(1, a_b.unsqueeze(1)).squeeze(1)
            td = y - q_sa

            q_loss = (td * td - (h_sa - y) ** 2).mean()
            opt_q.zero_grad()
            q_loss.backward()
            torch.nn.utils.clip_grad_norm_(q_net.parameters(), grad_clip)
            opt_q.step()
            sched_q.step()
            sched_h.step()
            with torch.no_grad():
                for p in q_net.parameters():
                    p.clamp_(-param_clip, param_clip)
            last_td = float((td * td).mean().item())
            global_step += 1

            if eval_every > 0 and eval_callback is not None and global_step % eval_every == 0:
                r_eval = eval_callback(global_step)
                learning_curve.append((int(global_step), float(r_eval)))

        print(
            f"  [round {k+1:2d}/{outer_rounds}] step={global_step:6d}  "
            f"td={last_td:.4f}  h_loss={last_hloss:.4f}"
            + (f"  eval={learning_curve[-1][1]:.2f}" if learning_curve else "")
        )

    return {"learning_curve": learning_curve, "total_q_steps": total_q_steps}


def evaluate_greedy(env, q_net, episodes, seed, device, success_threshold):
    q_net.eval()
    ep_rewards = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        total_r, done = 0.0, False
        while not done:
            with torch.no_grad():
                qv = q_net(torch.tensor(obs[None], dtype=torch.float32, device=device))
                action = int(qv.argmax(dim=-1).item())
            obs, reward, term, trunc, _ = env.step(action)
            done = term or trunc
            total_r += float(reward)
        ep_rewards.append(total_r)
    q_net.train()
    arr = np.array(ep_rewards)
    return {
        "mean_episode_reward": float(arr.mean()),
        "std_episode_reward": float(arr.std()),
        "success_rate": float(np.mean(arr >= success_threshold)),
    }


def run_single_seed(seed, cfg, env_name, trans, n_obs, n_actions, gamma, device, eval_episodes, eval_every, linear=False):
    trans_s, trans_a, trans_r, trans_s_next, trans_done = trans
    np.random.seed(seed)
    torch.manual_seed(seed)

    Net = LinearQ if linear else QNetwork
    q_net = Net(n_obs, n_actions, cfg["hidden_dim"]).to(device)
    h_net = Net(n_obs, n_actions, cfg["hidden_dim"]).to(device)
    orthogonal_init_(q_net)
    orthogonal_init_(h_net)

    eval_env = gym.make(env_name)

    def _eval(step):
        return evaluate_greedy(
            eval_env, q_net, eval_episodes, seed + step, device, cfg["success_threshold"]
        )["mean_episode_reward"]

    curve_init = [(0, float(_eval(0)))] if eval_every > 0 else []

    logs = train_brm_fpi(
        trans_s, trans_a, trans_r, trans_s_next, trans_done,
        q_net, h_net, gamma, cfg["lr_q"], cfg["lr_h"],
        cfg["outer_rounds"], cfg["inner_steps"], cfg["h_steps_per_q"], cfg["batch_size"],
        grad_clip=10.0, param_clip=10.0, device=device, seed=seed + 303,
        eval_every=eval_every, eval_callback=_eval if eval_every > 0 else None,
    )
    eval_env.close()
    return curve_init + logs["learning_curve"], logs["total_q_steps"]


def main():
    ap = argparse.ArgumentParser(description="Antos BRM-FPI neural baseline.")
    ap.add_argument("--env_name", type=str, default="CartPole-v1", choices=list(ENV_CONFIGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--eval_episodes", type=int, default=20)
    ap.add_argument("--final_window_frac", type=float, default=0.2, help="Last-fraction of eval points averaged for the reported cell.")
    ap.add_argument("--dataset_dir", type=str, default=str(_REPO_ROOT / "Dataset"))
    ap.add_argument("--output_dir", type=str, default=None)
    ap.add_argument("--torch_num_threads", type=int, default=4)
    ap.add_argument("--outer_rounds", type=int, default=None, help="Override K (keep outer_rounds*inner_steps = Off-GLADIUS train_steps for a matched budget).")
    ap.add_argument("--inner_steps", type=int, default=None, help="Override inner PEval steps per round.")
    ap.add_argument("--lr_q", type=float, default=None, help="Override the Q-descent learning rate (baseline tuning).")
    ap.add_argument("--lr_h", type=float, default=None, help="Override the dual-ascent learning rate (baseline tuning).")
    ap.add_argument("--h_steps_per_q", type=int, default=None, help="Override dual-ascent updates per Q descent (match Off-GLADIUS xi_steps_per_q).")
    ap.add_argument("--linear", action="store_true", help="Swap the MLP for a linear Q/h (same training loop) — faithfulness check in the linear regime.")
    args = ap.parse_args()

    torch.set_num_threads(args.torch_num_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = dict(ENV_CONFIGS[args.env_name])
    if args.outer_rounds is not None:
        cfg["outer_rounds"] = args.outer_rounds
    if args.inner_steps is not None:
        cfg["inner_steps"] = args.inner_steps
    if args.lr_q is not None:
        cfg["lr_q"] = args.lr_q
    if args.lr_h is not None:
        cfg["lr_h"] = args.lr_h
    if args.h_steps_per_q is not None:
        cfg["h_steps_per_q"] = args.h_steps_per_q

    out_dir = Path(args.output_dir) if args.output_dir else _REPO_ROOT / "results" / f"brm_fpi_{args.env_name.replace('-', '')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"  Antos BRM-FPI  —  {args.env_name}")
    print("=" * 70)
    print(f"  device={device}  seeds={args.seeds}")
    print(f"  outer_rounds={cfg['outer_rounds']}  inner_steps={cfg['inner_steps']}  "
          f"h_steps_per_q={cfg['h_steps_per_q']}  "
          f"(total Q-steps={cfg['outer_rounds']*cfg['inner_steps']}, "
          f"grad updates={cfg['outer_rounds']*cfg['inner_steps']*(cfg['h_steps_per_q']+1):,})")


    env = gym.make(args.env_name)
    n_obs = int(env.observation_space.shape[0])
    n_actions = int(env.action_space.n)
    env.close()


    npz_path = Path(args.dataset_dir) / cfg["dataset"]
    data = np.load(npz_path)
    trans = (
        data["obs"].astype(np.float32), data["act"].astype(np.int64),
        data["rew"].astype(np.float32), data["obs2"].astype(np.float32),
        data["done"].astype(bool),
    )
    bc_return = float(data["episode_returns"].mean())
    print(f"  dataset={npz_path.name}  {len(trans[0]):,} transitions  BC_return={bc_return:.2f}")


    t0 = time.time()
    all_curves = []
    for i, seed in enumerate(args.seeds):
        print(f"\n  ── Seed {seed} ({i+1}/{len(args.seeds)}) ──")
        curve, total_q_steps = run_single_seed(
            seed, cfg, args.env_name, trans, n_obs, n_actions, args.gamma,
            device, args.eval_episodes, args.eval_every, linear=args.linear,
        )
        all_curves.append(curve)
        print(f"  Seed {seed} done. final_reward={curve[-1][1]:.2f}")
    wall_sec = time.time() - t0
    print(f"\n  All seeds done in {wall_sec:.1f}s.")


    steps = [x[0] for x in all_curves[0]]
    matrix = np.array([[x[1] for x in c] for c in all_curves])
    window_start = max(0, int(len(steps) * (1 - args.final_window_frac)))
    per_seed_final = matrix[:, window_start:].mean(axis=1)
    cell_mean = float(per_seed_final.mean())
    cell_std = float(per_seed_final.std())


    per_seed_best = matrix.max(axis=1)
    per_seed_best_step = [int(steps[i]) for i in matrix.argmax(axis=1)]
    best_mean = float(per_seed_best.mean())
    best_std = float(per_seed_best.std())

    summary = {
        "algorithm": "antos_brm_fpi",
        "env": args.env_name,
        "device": device.type,
        "seeds": args.seeds,
        "gamma": args.gamma,
        "config": cfg,
        "bc_return": bc_return,
        "total_q_steps": total_q_steps,
        "total_grad_updates": cfg["outer_rounds"] * cfg["inner_steps"] * (cfg["h_steps_per_q"] + 1),
        "wall_clock_sec": wall_sec,
        "final_window_frac": args.final_window_frac,
        "final_mean_reward": float(matrix[:, -1].mean()),
        "final_std_reward": float(matrix[:, -1].std()),
        "cell_mean_last_window": cell_mean,
        "cell_std_last_window": cell_std,
        "cell_mean_peak": best_mean,
        "cell_std_peak": best_std,
        "per_seed_final_window": per_seed_final.tolist(),
        "per_seed_peak": per_seed_best.tolist(),
        "per_seed_peak_step": per_seed_best_step,
        "learning_curve_steps": steps,
        "learning_curve_mean": matrix.mean(axis=0).tolist(),
        "learning_curve_std": matrix.std(axis=0).tolist(),


        "learning_curve_per_seed": matrix.tolist(),
    }
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2))

    print(f"\nResults → {out_dir}/summary_{tag}.json")
    print(f"  final (last point) mean={summary['final_mean_reward']:.2f} ± {summary['final_std_reward']:.2f}")
    print(
        f"\nBRM-FPI ({args.env_name}): "
        f"{cell_mean:.2f} ± {cell_std:.2f}  "
        f"(n={len(args.seeds)} seeds, last {args.final_window_frac*100:.0f}% of eval points)  "
        f"| peak={best_mean:.2f} ± {best_std:.2f}  | wall={wall_sec:.1f}s"
    )


if __name__ == "__main__":
    main()
