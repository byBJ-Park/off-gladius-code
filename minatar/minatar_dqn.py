#!/usr/bin/env python
"""
Behaviour policy for the MinAtar datasets: the DQN of Young & Tian (2019).

conv 16 filters 3x3 -> ReLU -> flatten -> linear 128 -> ReLU -> linear 6
Adam 2.5e-4, replay 100k, batch 32, target update 1000, epsilon 1.0 -> 0.1 over
100k frames, gamma 0.99. Every `eval_every` frames the greedy policy is
evaluated and a checkpoint is written, so the "medium" checkpoint (closest to
50% of the final score) can be picked afterwards by pick_medium.py.

Usage:
    python minatar_dqn.py --game breakout --frames 2000000
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from minatar import Environment

_HERE = Path(__file__).resolve().parent


class ConvQ(nn.Module):
    """The MinAtar DQN encoder, shared by every network in this study."""

    def __init__(self, in_channels: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1)
        self.fc = nn.Linear(16 * 8 * 8, hidden)
        self.out = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, 10, 10) float
        h = F.relu(self.conv(x))
        h = F.relu(self.fc(h.flatten(1)))
        return self.out(h)


def obs_to_tensor(obs: np.ndarray, device) -> torch.Tensor:
    # minatar state is (10, 10, C) bool -> (1, C, 10, 10) float
    return torch.tensor(obs, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0)


def evaluate(game: str, net: ConvQ, episodes: int, device, seed: int, max_steps: int = 10000) -> float:
    env = Environment(game, sticky_action_prob=0.1, difficulty_ramping=True)
    env.seed(seed)
    net.eval()
    rets = []
    for ep in range(episodes):
        env.reset()
        total, done, t = 0.0, False, 0
        while not done and t < max_steps:
            with torch.no_grad():
                a = int(net(obs_to_tensor(env.state(), device)).argmax(1).item())
            r, done = env.act(a)
            total += r
            t += 1
        rets.append(total)
    net.train()
    return float(np.mean(rets))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--game", required=True, choices=["breakout", "freeway", "space_invaders", "asterix", "seaquest"])
    p.add_argument("--frames", type=int, default=2_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval_every", type=int, default=50_000)
    p.add_argument("--eval_episodes", type=int, default=20)
    p.add_argument("--replay", type=int, default=100_000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--target_update", type=int, default=1000)
    p.add_argument("--eps_end", type=float, default=0.1)
    p.add_argument("--eps_frames", type=int, default=100_000)
    p.add_argument("--learn_start", type=int, default=5000)
    p.add_argument("--output_dir", type=str, default=None)
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir or (_HERE / "behaviour" / args.game))
    out.mkdir(parents=True, exist_ok=True)

    env = Environment(args.game, sticky_action_prob=0.1, difficulty_ramping=True)
    env.seed(args.seed)
    n_actions = env.num_actions()
    in_ch = env.state().shape[2]
    q = ConvQ(in_ch, n_actions).to(device)
    q_tgt = ConvQ(in_ch, n_actions).to(device)
    q_tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=args.lr)

    buf_s = np.zeros((args.replay, in_ch, 10, 10), dtype=np.bool_)
    buf_a = np.zeros(args.replay, dtype=np.int64)
    buf_r = np.zeros(args.replay, dtype=np.float32)
    buf_s2 = np.zeros((args.replay, in_ch, 10, 10), dtype=np.bool_)
    buf_d = np.zeros(args.replay, dtype=np.bool_)
    ptr, size = 0, 0

    log = []
    env.reset()
    s = env.state().transpose(2, 0, 1)
    ep_ret, ep_len, recent = 0.0, 0, deque(maxlen=20)
    t0 = time.time()
    for frame in range(1, args.frames + 1):
        eps = max(args.eps_end, 1.0 - (1.0 - args.eps_end) * frame / args.eps_frames)
        if random.random() < eps:
            a = random.randrange(n_actions)
        else:
            with torch.no_grad():
                a = int(q(torch.tensor(s[None], dtype=torch.float32, device=device)).argmax(1).item())
        r, done = env.act(a)
        s2 = env.state().transpose(2, 0, 1)
        ep_ret += r; ep_len += 1
        if ep_len >= 10000:
            done = True
        buf_s[ptr], buf_a[ptr], buf_r[ptr], buf_s2[ptr], buf_d[ptr] = s, a, r, s2, done
        ptr = (ptr + 1) % args.replay; size = min(size + 1, args.replay)
        s = s2
        if done:
            recent.append(ep_ret)
            env.reset(); s = env.state().transpose(2, 0, 1); ep_ret, ep_len = 0.0, 0

        if frame >= args.learn_start:
            idx = np.random.randint(0, size, size=args.batch_size)
            bs = torch.tensor(buf_s[idx], dtype=torch.float32, device=device)
            ba = torch.tensor(buf_a[idx], device=device)
            br = torch.tensor(buf_r[idx], device=device)
            bs2 = torch.tensor(buf_s2[idx], dtype=torch.float32, device=device)
            bd = torch.tensor(buf_d[idx], dtype=torch.float32, device=device)
            with torch.no_grad():
                y = br + args.gamma * (1.0 - bd) * q_tgt(bs2).max(1).values
            qsa = q(bs).gather(1, ba[:, None]).squeeze(1)
            loss = F.smooth_l1_loss(qsa, y)
            opt.zero_grad(); loss.backward(); opt.step()
            if frame % args.target_update == 0:
                q_tgt.load_state_dict(q.state_dict())

        if frame % args.eval_every == 0:
            score = evaluate(args.game, q, args.eval_episodes, device, seed=10_000 + frame)
            ckpt = out / f"ckpt_{frame:08d}.pt"
            torch.save({"state_dict": q.state_dict(), "in_channels": in_ch, "n_actions": n_actions,
                        "frame": frame, "greedy_score": score}, ckpt)
            log.append({"frame": frame, "greedy_score": score,
                        "train_recent_mean": float(np.mean(recent)) if recent else None,
                        "eps": eps, "elapsed_s": time.time() - t0})
            (out / "log.json").write_text(json.dumps(log, indent=1))
            print(f"[{args.game}] frame {frame:8d}  greedy={score:7.2f}  train_recent={log[-1]['train_recent_mean']}"
                  f"  eps={eps:.2f}  {time.time() - t0:6.0f}s", flush=True)
    print("DQN_DONE", flush=True)


if __name__ == "__main__":
    main()
