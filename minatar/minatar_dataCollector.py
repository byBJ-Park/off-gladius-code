#!/usr/bin/env python
"""
Mixed offline dataset for one MinAtar game, mirroring the control-task datasets
(D_*_medium_mixed_1m.npz): 70% of episodes from the "medium" DQN checkpoint
acting epsilon-greedy, 30% from uniform-random actions, 1M transitions.

Stored keys match the other datasets so the training scripts share a loader:
    obs (N,10,10,C) uint8 | act (N,) int64 | rew (N,) float32
    obs2 (N,10,10,C) uint8 | done (N,) bool | episode_returns (E,) float32
plus a setup.txt with the checkpoint, its greedy score and the dataset mean.

Usage:
    python minatar_dataCollector.py --game breakout --ckpt behaviour/breakout/ckpt_00500000.pt
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from minatar import Environment

from minatar_dqn import ConvQ, obs_to_tensor

_HERE = Path(__file__).resolve().parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--game", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--total", type=int, default=1_000_000)
    p.add_argument("--random_ratio", type=float, default=0.3)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--max_ep_len", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=str, default=None)
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device)
    net = ConvQ(ck["in_channels"], ck["n_actions"]).to(device)
    net.load_state_dict(ck["state_dict"]); net.eval()

    env = Environment(args.game, sticky_action_prob=0.1, difficulty_ramping=True)
    env.seed(args.seed)
    n_actions = env.num_actions()
    C = env.state().shape[2]

    obs = np.zeros((args.total, 10, 10, C), dtype=np.uint8)
    obs2 = np.zeros_like(obs)
    act = np.zeros(args.total, dtype=np.int64)
    rew = np.zeros(args.total, dtype=np.float32)
    done_arr = np.zeros(args.total, dtype=np.bool_)
    ep_returns, ep_kinds = [], []

    n = 0
    while n < args.total:
        random_episode = random.random() < args.random_ratio
        env.reset(); s = env.state(); total, t, done = 0.0, 0, False
        while not done and n < args.total:
            if random_episode or random.random() < args.epsilon:
                a = random.randrange(n_actions)
            else:
                with torch.no_grad():
                    a = int(net(obs_to_tensor(s, device)).argmax(1).item())
            r, done = env.act(a)
            s2 = env.state(); t += 1
            if t >= args.max_ep_len:
                done = True
            obs[n], act[n], rew[n], obs2[n], done_arr[n] = s, a, r, s2, done
            n += 1; total += r; s = s2
        ep_returns.append(total); ep_kinds.append("random" if random_episode else "medium")
        if len(ep_returns) % 200 == 0:
            print(f"  {n:8d}/{args.total}  episodes={len(ep_returns)}  mean_return={np.mean(ep_returns):.2f}", flush=True)

    ep_returns = np.array(ep_returns, dtype=np.float32); kinds = np.array(ep_kinds)
    out = Path(args.output or (_HERE.parent / "Dataset" / f"D_MinAtar_{args.game}_medium_mixed_1m.npz"))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, obs=obs, act=act, rew=rew, obs2=obs2, done=done_arr, episode_returns=ep_returns)
    setup = (f"game={args.game}\nckpt={args.ckpt}\nckpt_greedy_score={ck['greedy_score']:.3f}\n"
             f"ckpt_frame={ck['frame']}\ntransitions={n}\nepisodes={len(ep_returns)}\n"
             f"random_ratio={args.random_ratio}\nepsilon={args.epsilon}\n"
             f"dataset_mean_return={ep_returns.mean():.3f}\n"
             f"medium_episode_mean={ep_returns[kinds == 'medium'].mean():.3f}\n"
             f"random_episode_mean={ep_returns[kinds == 'random'].mean():.3f}\n")
    out.with_suffix(".setup.txt").write_text(setup)
    print(setup); print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
