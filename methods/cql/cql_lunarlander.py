from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym


_REPO_ROOT = Path(__file__).resolve().parents[2]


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


def to_python_types(obj):
    if isinstance(obj, dict):
        return {k: to_python_types(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_python_types(v) for v in obj]
    if isinstance(obj, np.integer):  return int(obj)
    if isinstance(obj, np.floating): return float(obj)
    if isinstance(obj, np.ndarray):  return obj.tolist()
    if isinstance(obj, np.bool_):    return bool(obj)
    return obj


class QNetwork(nn.Module):

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_cql(
    trans_s:      np.ndarray,
    trans_a:      np.ndarray,
    trans_r:      np.ndarray,
    trans_s_next: np.ndarray,
    trans_done:   np.ndarray,
    q_net:        QNetwork,
    gamma:        float,
    cql_alpha:    float,
    lr:           float,
    steps:        int,
    batch_size:   int,
    grad_clip:    float,
    target_update_freq: int,
    device:       torch.device,
    seed:         int,
    eval_every:   int = 0,
    eval_callback=None,
) -> dict:
    n_trans  = len(trans_s)
    rng      = np.random.default_rng(seed)
    opt      = torch.optim.Adam(q_net.parameters(), lr=lr)
    q_target = copy.deepcopy(q_net).to(device)
    q_target.eval()

    learning_curve: list[tuple[int, float]] = []

    for step in range(1, steps + 1):

        idx    = rng.integers(0, n_trans, size=batch_size)
        s_b    = torch.tensor(trans_s[idx],      dtype=torch.float32, device=device)
        a_b    = torch.tensor(trans_a[idx],      dtype=torch.long,    device=device)
        r_b    = torch.tensor(trans_r[idx],      dtype=torch.float32, device=device)
        sn_b   = torch.tensor(trans_s_next[idx], dtype=torch.float32, device=device)
        done_b = torch.tensor(trans_done[idx],   dtype=torch.float32, device=device)

        with torch.no_grad():
            max_q_next = q_target(sn_b).max(dim=-1).values
            y = r_b + gamma * (1.0 - done_b) * max_q_next

        q_all  = q_net(s_b)
        q_sa   = q_all.gather(1, a_b.unsqueeze(1)).squeeze(1)

        bellman_loss = F.mse_loss(q_sa, y)
        cql_loss     = (torch.logsumexp(q_all, dim=-1) - q_sa).mean()
        loss         = bellman_loss + cql_alpha * cql_loss

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q_net.parameters(), grad_clip)
        opt.step()

        if step % target_update_freq == 0:
            q_target.load_state_dict(q_net.state_dict())

        if step % 500 == 0 or step == 1:
            print(
                f"  step {step:5d}/{steps}"
                f"  bellman={float(bellman_loss):.4f}"
                f"  cql={float(cql_loss):.4f}"
                f"  total={float(loss):.4f}"
                f"  q_mean={float(q_all.mean()):.3f}"
            )

        if eval_every > 0 and eval_callback is not None and step % eval_every == 0:
            r = eval_callback(step)
            learning_curve.append((int(step), float(r)))
            print(f"  [eval] step={step}  mean_reward={r:.2f}")

    return {"learning_curve": learning_curve}


def evaluate_q_policy_rollouts(
    env,
    q_net:             QNetwork,
    episodes:          int,
    seed:              int,
    device:            torch.device,
    temperature:       float = 0.0,
    success_threshold: float = 200.0,
) -> dict:
    q_net.eval()
    rng = np.random.default_rng(seed)
    ep_rewards: list[float] = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        total_r = 0.0
        done = False
        while not done:
            with torch.no_grad():
                q_vals = q_net(torch.tensor(obs[None], dtype=torch.float32,
                                            device=device)).cpu().numpy()[0]
            if temperature <= 0.0:
                action = int(np.argmax(q_vals))
            else:
                logits = q_vals / temperature
                logits -= logits.max()
                probs  = np.exp(logits) / np.exp(logits).sum()
                action = int(rng.choice(len(probs), p=probs))
            obs, reward, terminated, truncated, _ = env.step(action)
            done     = terminated or truncated
            total_r += float(reward)
        ep_rewards.append(total_r)

    q_net.train()
    arr = np.array(ep_rewards)
    return {
        "mean_episode_reward": float(arr.mean()),
        "std_episode_reward":  float(arr.std()),
        "success_rate":        float(np.mean(arr >= success_threshold)),
        "episodes":            int(episodes),
    }


def plot_learning_curve(
    steps:            list[int],
    means:            np.ndarray,
    stds:             np.ndarray,
    bc_baseline:      float,
    solved_threshold: float,
    out_path:         Path,
    env_name:         str = "LunarLander-v3",
    n_seeds:          int = 1,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [plot] matplotlib not available — skipping.")
        return

    fig, ax = plt.subplots(figsize=(7, 4))

    color = "tab:blue"
    label = f"CQL (n={n_seeds})" if n_seeds > 1 else "CQL"
    ax.plot(steps, means, color=color, label=label, linewidth=2)
    ax.fill_between(steps, means - stds, means + stds, color=color, alpha=0.2)

    ax.axhline(bc_baseline, color="tab:green", linestyle="--", linewidth=1.5,
               label=f"dataset mean ({bc_baseline:.1f})")
    ax.axhline(solved_threshold, color="tab:orange", linestyle="--", linewidth=1.5,
               label=f"solved ({solved_threshold:.0f})")

    ax.set_xlabel("Gradient Step")
    ax.set_ylabel("Average Episode Return")
    ax.set_title(env_name)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  [plot] Saved → {out_path}")


def parse_args() -> argparse.Namespace:
    default_dataset = str(
        _REPO_ROOT / "Dataset" / "D_LunarLander_medium_mixed_1m.npz"
    )
    parser = argparse.ArgumentParser(
        description="CQL for LunarLander-v3 from a fixed offline dataset."
    )
    parser.add_argument("--seeds",               type=int,   nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--gamma",               type=float, default=0.99)
    parser.add_argument("--train_temperature",   type=float, default=1.0,
                        help="Boltzmann temperature for eval policy (0=greedy).")
    parser.add_argument("--dataset_path",        type=str,   default=default_dataset)
    parser.add_argument("--hidden_dim",          type=int,   default=128)
    parser.add_argument("--train_steps",         type=int,   default=50000)
    parser.add_argument("--batch_size",          type=int,   default=1024)
    parser.add_argument("--lr",                  type=float, default=1e-3)
    parser.add_argument("--cql_alpha",           type=float, default=1.0)
    parser.add_argument("--target_update_freq",  type=int,   default=100)
    parser.add_argument("--reward_scale",        type=float, default=1.0)
    parser.add_argument("--grad_clip",           type=float, default=10.0)
    parser.add_argument("--torch_num_threads",   type=int,   default=1)
    parser.add_argument("--eval_every",          type=int,   default=500)
    parser.add_argument("--eval_episodes_online",type=int,   default=20)
    parser.add_argument("--output_dir",          type=str,
                        default=default_results_dir("lunarlander_cql_run"))
    return parser.parse_args()


def run_single_seed(
    seed:          int,
    args,
    trans_s:       np.ndarray,
    trans_a:       np.ndarray,
    trans_r:       np.ndarray,
    trans_s_next:  np.ndarray,
    trans_done:    np.ndarray,
    n_obs:         int,
    n_actions:     int,
    success_threshold: float,
    device:        torch.device,
) -> list[tuple[int, float]]:
    np.random.seed(seed)
    torch.manual_seed(seed)

    q_net = QNetwork(n_obs, n_actions, args.hidden_dim).to(device)

    eval_env = gym.make("LunarLander-v3")

    def _eval_callback(step: int) -> float:
        return evaluate_q_policy_rollouts(
            env=eval_env, q_net=q_net,
            episodes=args.eval_episodes_online,
            seed=seed + step, device=device,
            temperature=args.train_temperature,
            success_threshold=success_threshold,
        )["mean_episode_reward"]

    curve_init = []
    if args.eval_every > 0:
        r0 = _eval_callback(0)
        curve_init = [(0, float(r0))]

    result = train_cql(
        trans_s=trans_s, trans_a=trans_a, trans_r=trans_r,
        trans_s_next=trans_s_next, trans_done=trans_done,
        q_net=q_net,
        gamma=args.gamma,
        cql_alpha=args.cql_alpha,
        lr=args.lr,
        steps=args.train_steps,
        batch_size=args.batch_size,
        grad_clip=args.grad_clip,
        target_update_freq=args.target_update_freq,
        device=device,
        seed=seed + 303,
        eval_every=args.eval_every,
        eval_callback=_eval_callback if args.eval_every > 0 else None,
    )
    eval_env.close()

    return curve_init + result["learning_curve"]


def main() -> None:
    args = parse_args()

    torch.set_num_threads(args.torch_num_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = resolve_results_dir(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  CQL  —  LunarLander-v3")
    print("=" * 70)
    print(f"  Output : {out_dir}")
    print(f"  seeds={args.seeds}  gamma={args.gamma}  cql_alpha={args.cql_alpha}")


    env = gym.make("LunarLander-v3")
    n_obs     = int(env.observation_space.shape[0])
    n_actions = int(env.action_space.n)
    success_threshold = 200.0
    env.close()


    npz_path = Path(args.dataset_path)
    if not npz_path.is_absolute():
        npz_path = _REPO_ROOT / args.dataset_path
    print(f"\n[1/3] Loading dataset from {npz_path} ...")
    data         = np.load(npz_path)
    trans_s      = data["obs"].astype(np.float32)
    trans_a      = data["act"].astype(np.int64)
    trans_r      = data["rew"].astype(np.float32) * args.reward_scale
    trans_s_next = data["obs2"].astype(np.float32)
    trans_done   = data["done"].astype(bool)
    ep_returns   = data["episode_returns"]
    print(f"      {len(trans_s):,} transitions | {len(ep_returns)} episodes"
          f"  mean_return={ep_returns.mean():.2f}  success(≥200)={np.mean(ep_returns>=200)*100:.1f}%"
          f"  reward_scale={args.reward_scale}")


    print(f"\n[2/3] Training {len(args.seeds)} seeds × {args.train_steps} steps ...")
    t0 = time.time()
    all_curves: list[list[tuple[int, float]]] = []

    for i, seed in enumerate(args.seeds):
        print(f"\n  ── Seed {seed} ({i+1}/{len(args.seeds)}) ──")
        curve = run_single_seed(
            seed=seed, args=args,
            trans_s=trans_s, trans_a=trans_a, trans_r=trans_r,
            trans_s_next=trans_s_next, trans_done=trans_done,
            n_obs=n_obs, n_actions=n_actions,
            success_threshold=success_threshold,
            device=device,
        )
        all_curves.append(curve)
        print(f"  Seed {seed} done. final_reward={curve[-1][1]:.2f}")

    print(f"\n  All seeds done in {time.time() - t0:.1f}s.")


    print(f"\n[3/3] Aggregating and plotting ...")
    steps  = [x[0] for x in all_curves[0]]
    matrix = np.array([[x[1] for x in curve] for curve in all_curves])
    agg_means = matrix.mean(axis=0)
    agg_stds  = matrix.std(axis=0)

    tag = (f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
           f"_bs{args.batch_size}"
           f"_alpha{args.cql_alpha}"
           f"_rs{args.reward_scale}")

    lc_data = {
        "seeds": args.seeds, "steps": steps,
        "means": agg_means.tolist(), "stds": agg_stds.tolist(),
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
        steps=steps, means=agg_means, stds=agg_stds,
        bc_baseline=float(ep_returns.mean()),
        solved_threshold=success_threshold,
        out_path=out_dir / f"learning_curve_{tag}.png",
        env_name="LunarLander-v3",
        n_seeds=len(args.seeds),
    )

    results = {
        "algorithm":           "cql",
        "env":                 "LunarLander-v3",
        "seeds":               args.seeds,
        "gamma":               float(args.gamma),
        "cql_alpha":           float(args.cql_alpha),
        "lr":                  float(args.lr),
        "batch_size":          int(args.batch_size),
        "target_update_freq":  int(args.target_update_freq),
        "reward_scale":        float(args.reward_scale),
        "train_steps":         int(args.train_steps),
        "dataset_path":        str(npz_path),
        "dataset_mean_return": float(ep_returns.mean()),
        "final_mean_reward":   float(agg_means[-1]),
        "final_std_reward":    float(agg_stds[-1]),
        "final_success_rate":  float(np.mean(matrix[:, -1] >= success_threshold)),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(to_python_types(results), fh, indent=2)

    print(f"\nResults saved to {out_dir}/")
    print(f"  summary.json  learning_curve_{tag}.{{png,json,npz}}")
    print(f"  final mean={agg_means[-1]:.2f} ± {agg_stds[-1]:.2f}")


if __name__ == "__main__":
    main()
