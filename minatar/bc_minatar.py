#!/usr/bin/env python
"""Behavior cloning on a MinAtar dataset with the DQN conv encoder; reference row.

Usage: python bc_minatar.py --game breakout --seeds 0 [--train_steps 5000]
Writes learning_curve_*.npz / summary.json in the shape the other scripts use.
"""
import argparse, json, time
from datetime import datetime
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from minatar_dqn import ConvQ
from minatar_env import make_minatar

_ROOT = Path(__file__).resolve().parent.parent

def evaluate(env, net, episodes, seed, device):
    net.eval(); rets = []
    for ep in range(episodes):
        o, _ = env.reset(seed=seed + ep); d = False; tot = 0.0
        while not d:
            with torch.no_grad():
                a = int(net(torch.tensor(o[None], device=device)).argmax(1).item())
            o, r, term, trunc, _ = env.step(a); d = term or trunc; tot += r
        rets.append(tot)
    net.train(); return float(np.mean(rets))

p = argparse.ArgumentParser()
p.add_argument("--game", required=True); p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--train_steps", type=int, default=5000); p.add_argument("--batch_size", type=int, default=256)
p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--eval_episodes", type=int, default=20); p.add_argument("--output_dir", type=str, required=True)
a = p.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
data = np.load(_ROOT / "Dataset" / f"D_MinAtar_{a.game}_medium_mixed_1m.npz")
S = np.ascontiguousarray(data["obs"].transpose(0, 3, 1, 2)); A = data["act"].astype(np.int64)
C = S.shape[1]; env = make_minatar(a.game); nA = env.action_space.n
curves = []
for seed in a.seeds:
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = ConvQ(C, nA).to(device); opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    curve = [(0, evaluate(env, net, a.eval_episodes, seed, device))]
    for step in range(1, a.train_steps + 1):
        idx = rng.integers(0, len(S), size=a.batch_size)
        s = torch.tensor(S[idx], dtype=torch.float32, device=device); t = torch.tensor(A[idx], device=device)
        loss = F.cross_entropy(net(s), t); opt.zero_grad(); loss.backward(); opt.step()
        if step % a.eval_every == 0:
            r = evaluate(env, net, a.eval_episodes, seed + step, device); curve.append((step, r))
            print(f"  [eval] step={step}  mean_reward={r:.2f}  loss={loss.item():.3f}", flush=True)
    print(f"  Seed {seed} done. final_reward={curve[-1][1]:.2f}", flush=True); curves.append(curve)
steps = np.array([c[0] for c in curves[0]]); m = np.array([[v for _, v in c] for c in curves])
w0 = int(m.shape[1] * 0.8); per = m[:, w0:].mean(1)
tag = datetime.now().strftime("%Y%m%d_%H%M%S")
np.savez(out / f"learning_curve_{tag}_bs{a.batch_size}.npz", steps=steps, means=m.mean(0), stds=m.std(0), all_curves=m, seeds=np.array(a.seeds))
json.dump({"algorithm": "bc", "env": f"MinAtar/{a.game}", "seeds": a.seeds, "train_steps": a.train_steps, "lr": a.lr,
           "table1_final_reward_mean": float(per.mean()), "table1_final_reward_std": float(per.std()), "table1_window_frac": 0.2},
          open(out / "summary.json", "w"), indent=2)
print(f"  Table-1 cell: {per.mean():.2f} +/- {per.std():.2f}  (n={len(a.seeds)} seeds)")
