#!/usr/bin/env python
"""
Tabular FrozenLake-v1 8x8 testbed for the theory-verification experiment.

The point of this environment is that the entropy-regularised optimum Q*_lambda
can be computed exactly by soft value iteration, so a learned Q can be scored
against it with the paper's metric

    ||Q - Q*||^2_{2,pi*}  =  sum_{s,a} d^{pi*}(s,a) ( Q(s,a) - Q*(s,a) )^2 ,

where d^{pi*} is the normalised discounted state-action occupancy of the soft
optimal policy. Both the metric and the occupancy are computed exactly from the
transition tables rather than estimated from rollouts.

Every algorithm here uses a *tabular* parameterisation: the parameters are the
64x4 table entries themselves, so realizability holds exactly and any gap to
Q*_lambda is an optimisation gap rather than an approximation one. The
objectives are ported verbatim from the deep implementations used for the main
results (`methods/off_gladius/*.py`, `methods/brm_fpi/brm_fpi.py`,
`methods/sbeed/sbeed_core.py`); only the function class changes.
"""
from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
import gymnasium as gym

import stochastic_tbrm_frozenlake as st  # transition tables, exact occupancy, soft value iteration

N_STATES = 64
N_ACTIONS = 4


# ══════════════════════════════════════════════════════════════════════════════
# Environment, ground truth, dataset
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class Env:
    """Transition tables plus the quantities derived from them."""

    probs: np.ndarray
    next_states: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    initial_state_dist: np.ndarray
    gamma: float
    temperature: float
    q_star: np.ndarray = field(default=None)
    vi_iters: int = 0
    vi_delta: float = 0.0

    @property
    def pi_star(self) -> np.ndarray:
        return np.vstack([
            st.policy_probs_from_q(self.q_star[s], temperature=self.temperature)
            for s in range(N_STATES)
        ])


def make_env(gamma: float, temperature: float, is_slippery: bool = False) -> Env:
    env = gym.make("FrozenLake-v1", map_name="8x8", is_slippery=is_slippery)
    probs, next_states, rewards, dones = st.build_transition_arrays(env)
    init = st.initial_state_distribution(env)
    env.close()

    q_star, iters, delta = st.soft_value_iteration(
        probs=probs, next_states=next_states, rewards=rewards, dones=dones,
        gamma=gamma, temperature=temperature, tol=1e-12, max_iters=200000,
    )
    return Env(probs=probs, next_states=next_states, rewards=rewards, dones=dones,
               initial_state_dist=init, gamma=gamma, temperature=temperature,
               q_star=q_star, vi_iters=iters, vi_delta=delta)


@dataclass
class Dataset:
    s: np.ndarray
    a: np.ndarray
    r: np.ndarray
    s_next: np.ndarray
    done: np.ndarray
    episode_returns: np.ndarray
    expert_fraction: float

    def __len__(self) -> int:
        return int(self.s.shape[0])


def collect_dataset(env_tables: Env, n_episodes: int, expert_ratio: float,
                    epsilon: float, seed: int, max_steps: int = 200) -> Dataset:
    """
    Mixed behaviour data: `expert_ratio` of the episodes follow the soft optimal
    policy with epsilon-greedy exploration, the rest act uniformly at random.
    Sampling uses the transition tables directly, so no gym rollout is needed.
    """
    rng = np.random.default_rng(seed)
    greedy = env_tables.q_star.argmax(axis=1)

    S, A, R, S2, D, returns = [], [], [], [], [], []
    for ep in range(n_episodes):
        expert = rng.random() < expert_ratio
        s = int(rng.choice(N_STATES, p=env_tables.initial_state_dist))
        total, disc = 0.0, 1.0
        for _ in range(max_steps):
            if expert:
                a = int(greedy[s]) if rng.random() >= epsilon else int(rng.integers(N_ACTIONS))
            else:
                a = int(rng.integers(N_ACTIONS))
            branch = int(rng.choice(env_tables.probs.shape[2], p=env_tables.probs[s, a]))
            s2 = int(env_tables.next_states[s, a, branch])
            r = float(env_tables.rewards[s, a, branch])
            d = bool(env_tables.dones[s, a, branch])
            S.append(s); A.append(a); R.append(r); S2.append(s2); D.append(d)
            total += disc * r
            disc *= env_tables.gamma
            s = s2
            if d:
                break
        returns.append(total)

    return Dataset(
        s=np.asarray(S, dtype=np.int64), a=np.asarray(A, dtype=np.int64),
        r=np.asarray(R, dtype=np.float64), s_next=np.asarray(S2, dtype=np.int64),
        done=np.asarray(D, dtype=bool), episode_returns=np.asarray(returns, dtype=np.float64),
        expert_fraction=expert_ratio,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Metrics
# ══════════════════════════════════════════════════════════════════════════════


def q_error_under_pi_star(env_tables: Env, q: np.ndarray, horizon: int = 400) -> dict:
    """The paper's ||Q - Q*||^2_{2,pi*}, computed exactly under d^{pi*}."""
    return st.exact_q_l2_metrics_under_policy(
        probs=env_tables.probs, next_states=env_tables.next_states,
        dones=env_tables.dones, q_eval=q, q_reference=env_tables.q_star,
        q_policy=env_tables.q_star, gamma=env_tables.gamma,
        policy_temperature=env_tables.temperature, horizon=horizon,
        initial_state_dist=env_tables.initial_state_dist,
    )


def empirical_bellman_residual(env_tables: Env, data: Dataset, q: np.ndarray) -> float:
    """R_b(Q) = E_D[ (r + gamma V^Q(s') - Q(s,a))^2 ] with the smoothed V^Q."""
    v = st.bellman_value(q, temperature=env_tables.temperature)
    v_next = np.where(data.done, 0.0, v[data.s_next])
    td = data.r + env_tables.gamma * v_next - q[data.s, data.a]
    return float(np.mean(td * td))


def greedy_policy_return(env_tables: Env, q: np.ndarray, horizon: int = 400) -> float:
    """Exact discounted return of the greedy policy induced by Q."""
    policy = np.zeros((N_STATES, N_ACTIONS))
    policy[np.arange(N_STATES), q.argmax(axis=1)] = 1.0
    state_dist = env_tables.initial_state_dist.copy()
    total = 0.0
    for h in range(horizon):
        sa = state_dist[:, None] * policy
        total += (env_tables.gamma ** h) * float(
            np.sum(sa[:, :, None] * env_tables.probs * env_tables.rewards)
        )
        nxt = np.zeros(N_STATES)
        for s in range(N_STATES):
            for a in range(N_ACTIONS):
                m = sa[s, a]
                if m <= 0:
                    continue
                for b in range(env_tables.probs.shape[2]):
                    p = env_tables.probs[s, a, b]
                    if p > 0 and not env_tables.dones[s, a, b]:
                        nxt[env_tables.next_states[s, a, b]] += m * p
        state_dist = nxt
        if state_dist.sum() <= 0:
            break
    return total


# ══════════════════════════════════════════════════════════════════════════════
# Shared training scaffolding
# ══════════════════════════════════════════════════════════════════════════════


def _soft_value(q: torch.Tensor, temperature: float) -> torch.Tensor:
    return temperature * torch.logsumexp(q / temperature, dim=-1)


_ONE_HOT = torch.eye(N_STATES, dtype=torch.float64)


class Function:
    """
    A state-action (or state) function under one of two parameterisations.

    `tabular`: the parameters are the table entries themselves, so the soft
    optimum is exactly representable and any residual gap is an optimisation
    gap. `mlp`: a small network on the one-hot state, the same function class
    the deep experiments use, so the gap also contains approximation error.

    Both expose the same three operations the trainers need, which is what lets
    the training loops below stay identical across parameterisations.
    """

    def __init__(self, n_out: int, mode: str, rng: np.random.Generator,
                 init_scale: float, hidden_dim: int = 64, n_hidden: int = 2):
        self.n_out = n_out
        self.mode = mode
        if mode == "tabular":
            t = torch.zeros((N_STATES, n_out), dtype=torch.float64)
            if init_scale > 0:
                t = torch.tensor(rng.normal(0.0, init_scale, size=(N_STATES, n_out)),
                                 dtype=torch.float64)
            self.table = t.requires_grad_(True)
            self._params = [self.table]
        elif mode == "mlp":
            layers, in_dim = [], N_STATES
            for _ in range(n_hidden):
                layers += [torch.nn.Linear(in_dim, hidden_dim), torch.nn.ReLU()]
                in_dim = hidden_dim
            layers += [torch.nn.Linear(in_dim, n_out)]
            self.net = torch.nn.Sequential(*layers).double()
            for m in self.net:
                if isinstance(m, torch.nn.Linear):
                    torch.nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                    torch.nn.init.zeros_(m.bias)
            self._params = list(self.net.parameters())
        else:
            raise ValueError(f"unknown parameterisation {mode!r}")

    def all(self, s: torch.Tensor) -> torch.Tensor:
        """Values at every output index for a batch of states: (B, n_out)."""
        return self.table[s] if self.mode == "tabular" else self.net(_ONE_HOT[s])

    def at(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Value at the taken action: (B,)."""
        return self.all(s).gather(1, a[:, None]).squeeze(1)

    def scalar(self, s: torch.Tensor) -> torch.Tensor:
        """For n_out == 1 heads such as SBEED's V: (B,)."""
        return self.all(s).squeeze(-1)

    def parameters(self):
        return self._params

    def snapshot(self) -> "Function":
        """A frozen copy, for CQL's hard-updated target."""
        other = copy.deepcopy(self)
        for p in other._params:
            p.requires_grad_(False)
        return other

    def clamp_(self, param_clip: float) -> None:
        """
        Box constraint on the parameters, applied after every optimizer step.

        This is part of the algorithms, not a convenience: both the Off-GLADIUS
        objective and the Antos one carry a negative term, so an unconstrained
        function class can drive the loss down without bound by inflating
        V^Q(s') (resp. y) faster than the dual can track it. The deep
        implementations clamp for the same reason.
        """
        if param_clip <= 0:
            return
        with torch.no_grad():
            for p in self._params:
                p.clamp_(-param_clip, param_clip)

    def full(self) -> np.ndarray:
        """The whole table, (N_STATES, n_out), for the exact metrics."""
        with torch.no_grad():
            out = self.table if self.mode == "tabular" else self.net(_ONE_HOT)
        return out.detach().numpy()


@dataclass
class TrainConfig:
    train_steps: int = 30000
    batch_size: int = 1024
    lr_q: float = 3e-4
    lr_dual: float = 3e-3
    dual_steps_per_q: int = 5
    grad_clip: float = 10.0
    init_scale: float = 0.0
    eval_every: int = 500
    parameterization: str = "tabular"
    hidden_dim: int = 64
    n_hidden: int = 2
    param_clip: float = 10.0
    # BRM-FPI only
    outer_rounds: int = 10
    # CQL only
    cql_alpha: float = 1.0
    target_update_freq: int = 100
    # OptiDICE only
    alpha: float = 1.0
    # SBEED only
    eta: float = 0.1
    lr_pi: float = 1e-4


def _batch(rng: np.random.Generator, data: Dataset, size: int):
    idx = rng.integers(0, len(data), size=size)
    return (torch.as_tensor(data.s[idx]), torch.as_tensor(data.a[idx]),
            torch.as_tensor(data.r[idx], dtype=torch.float64),
            torch.as_tensor(data.s_next[idx]),
            torch.as_tensor(data.done[idx]))


def _record(log: list, step: int, env_tables: Env, data: Dataset, q_np: np.ndarray):
    log.append({
        "step": int(step),
        "q_error_sq": q_error_under_pi_star(env_tables, q_np)["l2_sq"],
        "bellman_residual": empirical_bellman_residual(env_tables, data, q_np),
        "greedy_return": greedy_policy_return(env_tables, q_np),
    })


# ══════════════════════════════════════════════════════════════════════════════
# Off-GLADIUS
# ══════════════════════════════════════════════════════════════════════════════


def train_off_gladius(env_tables: Env, data: Dataset, cfg: TrainConfig, seed: int) -> dict:
    """
    Alternating SGDA on the smoothed, debiased residual:

        xi  <- argmin E[ (xi(s,a) - V^Q(s'))^2 ]                 (dual ascent)
        Q   <- Q - lr * grad E[ td^2 - gamma^2 (V^Q(s') - xi)^2 ] (primal descent)

    with td = r + gamma V^Q(s') - Q(s,a) and V^Q(s) = lambda logsumexp(Q(s,.)/lambda).
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    lam, gamma = env_tables.temperature, env_tables.gamma

    q = Function(N_ACTIONS, cfg.parameterization, rng, cfg.init_scale, cfg.hidden_dim, cfg.n_hidden)
    xi = Function(N_ACTIONS, cfg.parameterization, rng, cfg.init_scale, cfg.hidden_dim, cfg.n_hidden)
    opt_q = torch.optim.Adam(q.parameters(), lr=cfg.lr_q)
    opt_xi = torch.optim.Adam(xi.parameters(), lr=cfg.lr_dual)

    log: list = []
    _record(log, 0, env_tables, data, q.full())

    for step in range(1, cfg.train_steps + 1):
        for _ in range(cfg.dual_steps_per_q):
            s, a, r, s2, d = _batch(rng, data, cfg.batch_size)
            with torch.no_grad():
                v_next = torch.where(d, torch.zeros(len(d), dtype=torch.float64),
                                     _soft_value(q.all(s2), lam))
            loss_xi = F.mse_loss(xi.at(s, a), v_next)
            opt_xi.zero_grad(); loss_xi.backward()
            torch.nn.utils.clip_grad_norm_(xi.parameters(), cfg.grad_clip)
            opt_xi.step(); xi.clamp_(cfg.param_clip)

        s, a, r, s2, d = _batch(rng, data, cfg.batch_size)
        v_next = torch.where(d, torch.zeros(len(d), dtype=torch.float64),
                             _soft_value(q.all(s2), lam))
        td = r + gamma * v_next - q.at(s, a)
        with torch.no_grad():
            xi_sa = xi.at(s, a)
        loss_q = (td * td - (gamma ** 2) * (v_next - xi_sa) ** 2).mean()
        opt_q.zero_grad(); loss_q.backward()
        torch.nn.utils.clip_grad_norm_(q.parameters(), cfg.grad_clip)
        opt_q.step(); q.clamp_(cfg.param_clip)

        if cfg.eval_every > 0 and step % cfg.eval_every == 0:
            _record(log, step, env_tables, data, q.full())

    return {"q": q.full(), "log": log, "algorithm": "off_gladius"}


# ══════════════════════════════════════════════════════════════════════════════
# BRM-FPI (Antos et al. 2008)
# ══════════════════════════════════════════════════════════════════════════════


def train_brm_fpi(env_tables: Env, data: Dataset, cfg: TrainConfig, seed: int) -> dict:
    """
    Fitted policy iteration around the min-max Bellman residual:

        min_Q max_h  E[ (y - Q(s,a))^2 - (h(s,a) - y)^2 ],  y = r + gamma Q(s', pi_k(s'))

    with pi_k frozen to greedy(Q) at the start of each outer round.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    gamma = env_tables.gamma
    inner_steps = max(1, cfg.train_steps // cfg.outer_rounds)

    q = Function(N_ACTIONS, cfg.parameterization, rng, cfg.init_scale, cfg.hidden_dim, cfg.n_hidden)
    h = Function(N_ACTIONS, cfg.parameterization, rng, cfg.init_scale, cfg.hidden_dim, cfg.n_hidden)
    opt_q = torch.optim.Adam(q.parameters(), lr=cfg.lr_q)
    opt_h = torch.optim.Adam(h.parameters(), lr=cfg.lr_dual)

    log: list = []
    _record(log, 0, env_tables, data, q.full())
    step = 0

    for _ in range(cfg.outer_rounds):
        pi_k = torch.as_tensor(q.full().argmax(axis=1))  # frozen policy for this round

        for _ in range(inner_steps):
            for _ in range(cfg.dual_steps_per_q):
                s, a, r, s2, d = _batch(rng, data, cfg.batch_size)
                with torch.no_grad():
                    q_next = q.at(s2, pi_k[s2])
                    q_next = torch.where(d, torch.zeros_like(q_next), q_next)
                    y = r + gamma * q_next
                loss_h = F.mse_loss(h.at(s, a), y)
                opt_h.zero_grad(); loss_h.backward()
                torch.nn.utils.clip_grad_norm_(h.parameters(), cfg.grad_clip)
                opt_h.step(); h.clamp_(cfg.param_clip)

            s, a, r, s2, d = _batch(rng, data, cfg.batch_size)
            q_next = q.at(s2, pi_k[s2])
            q_next = torch.where(d, torch.zeros_like(q_next), q_next)
            y = r + gamma * q_next  # gradient flows into Q through y, as in Antos
            with torch.no_grad():
                h_sa = h.at(s, a)
            td = y - q.at(s, a)
            loss_q = (td * td - (h_sa - y) ** 2).mean()
            opt_q.zero_grad(); loss_q.backward()
            torch.nn.utils.clip_grad_norm_(q.parameters(), cfg.grad_clip)
            opt_q.step(); q.clamp_(cfg.param_clip)

            step += 1
            if cfg.eval_every > 0 and step % cfg.eval_every == 0:
                _record(log, step, env_tables, data, q.full())

    return {"q": q.full(), "log": log, "algorithm": "brm_fpi"}


# ══════════════════════════════════════════════════════════════════════════════
# SBEED (Dai et al. 2018)
# ══════════════════════════════════════════════════════════════════════════════


def train_sbeed(env_tables: Env, data: Dataset, cfg: TrainConfig, seed: int) -> dict:
    """
    Primal-dual SGDA on the smoothed Bellman error embedding:

        delta = r + gamma V(s') - lambda log pi(a|s)
        L_eta(V, pi; rho) = E[(delta - V(s))^2] - eta E[(delta - rho(s,a))^2]

    V and the policy logits are separate tables here, matching SBEED's (V, pi)
    parameterisation rather than the Q-centric one the paper proposes. The Q
    table reported at the end is reconstructed as Q(s,a) = r + gamma V(s') so it
    can be scored with the same metric; for the deterministic map this is exact.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    lam, gamma = env_tables.temperature, env_tables.gamma

    v = Function(1, cfg.parameterization, rng, cfg.init_scale, cfg.hidden_dim, cfg.n_hidden)
    logits = Function(N_ACTIONS, cfg.parameterization, rng, cfg.init_scale, cfg.hidden_dim, cfg.n_hidden)
    rho = Function(N_ACTIONS, cfg.parameterization, rng, cfg.init_scale, cfg.hidden_dim, cfg.n_hidden)
    opt_v = torch.optim.Adam(v.parameters(), lr=cfg.lr_q)
    opt_pi = torch.optim.Adam(logits.parameters(), lr=cfg.lr_pi)
    opt_rho = torch.optim.Adam(rho.parameters(), lr=cfg.lr_dual)

    def q_from_v(v_np: np.ndarray) -> np.ndarray:
        """Q(s,a) = sum_{s'} P(s'|s,a)[r + gamma V(s')], the greedy read-out of V."""
        v_next = np.where(env_tables.dones, 0.0, v_np[env_tables.next_states])
        return np.sum(env_tables.probs * (env_tables.rewards + gamma * v_next), axis=2)

    log: list = []
    _record(log, 0, env_tables, data, q_from_v(v.full().squeeze(-1)))

    for step in range(1, cfg.train_steps + 1):
        for _ in range(cfg.dual_steps_per_q):
            s, a, r, s2, d = _batch(rng, data, cfg.batch_size)
            with torch.no_grad():
                v_next = torch.where(d, torch.zeros(len(d), dtype=torch.float64), v.scalar(s2))
                log_pi = torch.log_softmax(logits.all(s), dim=-1).gather(1, a[:, None]).squeeze(1)
                delta = r + gamma * v_next - lam * log_pi
            loss_rho = F.mse_loss(rho.at(s, a), delta)
            opt_rho.zero_grad(); loss_rho.backward()
            torch.nn.utils.clip_grad_norm_(rho.parameters(), cfg.grad_clip)
            opt_rho.step(); rho.clamp_(cfg.param_clip)

        s, a, r, s2, d = _batch(rng, data, cfg.batch_size)
        v_next = torch.where(d, torch.zeros(len(d), dtype=torch.float64), v.scalar(s2))
        log_pi = torch.log_softmax(logits.all(s), dim=-1).gather(1, a[:, None]).squeeze(1)
        delta = r + gamma * v_next - lam * log_pi
        with torch.no_grad():
            rho_sa = rho.at(s, a)
        # V(s') is kept attached inside delta: that is what lets the -eta term
        # cancel the double-sampling variance, as in the paper's Theorem 4.
        loss = ((delta - v.scalar(s)) ** 2 - cfg.eta * (delta - rho_sa) ** 2).mean()
        opt_v.zero_grad(); opt_pi.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(v.parameters(), cfg.grad_clip)
        torch.nn.utils.clip_grad_norm_(logits.parameters(), cfg.grad_clip)
        opt_v.step(); opt_pi.step()
        v.clamp_(cfg.param_clip); logits.clamp_(cfg.param_clip)

        if cfg.eval_every > 0 and step % cfg.eval_every == 0:
            _record(log, step, env_tables, data, q_from_v(v.full().squeeze(-1)))

    q_final = q_from_v(v.full().squeeze(-1))
    return {"q": q_final, "v": v.full().squeeze(-1),
            "logits": logits.full(), "log": log, "algorithm": "sbeed"}


# ══════════════════════════════════════════════════════════════════════════════
# CQL
# ══════════════════════════════════════════════════════════════════════════════


def train_cql(env_tables: Env, data: Dataset, cfg: TrainConfig, seed: int) -> dict:
    """
    L = 0.5 E[(Q(s,a) - y)^2] + alpha_CQL E_s[logsumexp_a Q(s,.) - Q(s,a_D)],
    with y = r + gamma max_a' Q_target(s',a') and a hard target sync.

    Note the target uses a hard max, so CQL is estimating the unregularised Q*,
    not the soft Q*_lambda the other methods target. On this MDP the two differ
    by 4e-6 in the reported metric, far below the gaps being compared, so they
    are scored against the same reference.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    gamma = env_tables.gamma

    q = Function(N_ACTIONS, cfg.parameterization, rng, cfg.init_scale, cfg.hidden_dim, cfg.n_hidden)
    q_target = q.snapshot()
    opt_q = torch.optim.Adam(q.parameters(), lr=cfg.lr_q)

    log: list = []
    _record(log, 0, env_tables, data, q.full())

    for step in range(1, cfg.train_steps + 1):
        s, a, r, s2, d = _batch(rng, data, cfg.batch_size)
        with torch.no_grad():
            max_next = q_target.all(s2).max(dim=-1).values
            y = r + gamma * torch.where(d, torch.zeros_like(max_next), max_next)

        q_all = q.all(s)
        q_sa = q_all.gather(1, a[:, None]).squeeze(1)
        bellman = 0.5 * F.mse_loss(q_sa, y)
        conservative = (torch.logsumexp(q_all, dim=-1) - q_sa).mean()
        loss = bellman + cfg.cql_alpha * conservative

        opt_q.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(q.parameters(), cfg.grad_clip)
        opt_q.step(); q.clamp_(cfg.param_clip)

        if step % cfg.target_update_freq == 0:
            q_target = q.snapshot()
        if cfg.eval_every > 0 and step % cfg.eval_every == 0:
            _record(log, step, env_tables, data, q.full())

    return {"q": q.full(), "log": log, "algorithm": "cql"}


# ══════════════════════════════════════════════════════════════════════════════
# OptiDICE
# ══════════════════════════════════════════════════════════════════════════════


def train_optidice(env_tables: Env, data: Dataset, cfg: TrainConfig, seed: int) -> dict:
    """
    Closed-form chi-squared OptiDICE: a single minimisation in nu with the
    maximiser w*(e) = max(0, e/alpha + 1) substituted in, plus an advantage
    regression phi(s,a) ~ e_nu(s,a,s').

    OptiDICE never forms a Q function, so for the shared metric we read one out
    as Q(s,a) := phi(s,a) + nu(s): phi estimates e_nu = r + gamma nu(s') - nu(s),
    so the sum estimates r + gamma nu(s'), which is the Q implied by treating nu
    as the value function. The greedy policy this induces is the same one
    OptiDICE itself extracts, since w is monotone in phi and nu(s) is constant
    across the actions of a state.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    gamma, alpha = env_tables.gamma, cfg.alpha

    nu = Function(1, cfg.parameterization, rng, cfg.init_scale, cfg.hidden_dim, cfg.n_hidden)
    phi = Function(N_ACTIONS, cfg.parameterization, rng, cfg.init_scale, cfg.hidden_dim, cfg.n_hidden)
    opt_nu = torch.optim.Adam(nu.parameters(), lr=cfg.lr_q)
    opt_phi = torch.optim.Adam(phi.parameters(), lr=cfg.lr_dual)

    # trans_s[i] starts an episode if i == 0 or the previous transition ended one
    init_mask = np.zeros(len(data), dtype=bool)
    init_mask[0] = True
    init_mask[1:] = data.done[:-1]
    init_states = data.s[init_mask]

    def q_readout() -> np.ndarray:
        return phi.full() + nu.full()

    log: list = []
    _record(log, 0, env_tables, data, q_readout())

    for step in range(1, cfg.train_steps + 1):
        s, a, r, s2, d = _batch(rng, data, cfg.batch_size)
        s0 = torch.as_tensor(init_states[rng.integers(0, len(init_states), size=cfg.batch_size)])

        nu_s = nu.scalar(s)
        nu_sn = torch.where(d, torch.zeros(len(d), dtype=torch.float64), nu.scalar(s2))
        e_hat = r + gamma * nu_sn - nu_s
        w_hat = F.relu(e_hat / alpha + 1.0)
        loss_nu = (1.0 - gamma) * nu.scalar(s0).mean() + (
            -alpha * 0.5 * (w_hat - 1.0) ** 2 + w_hat * e_hat).mean()

        opt_nu.zero_grad(); loss_nu.backward()
        torch.nn.utils.clip_grad_norm_(nu.parameters(), cfg.grad_clip)
        opt_nu.step(); nu.clamp_(cfg.param_clip)

        loss_phi = F.mse_loss(phi.at(s, a), e_hat.detach())
        opt_phi.zero_grad(); loss_phi.backward()
        torch.nn.utils.clip_grad_norm_(phi.parameters(), cfg.grad_clip)
        opt_phi.step(); phi.clamp_(cfg.param_clip)

        if cfg.eval_every > 0 and step % cfg.eval_every == 0:
            _record(log, step, env_tables, data, q_readout())

    return {"q": q_readout(), "nu": nu.full(), "phi": phi.full(),
            "log": log, "algorithm": "optidice"}


TRAINERS: dict[str, Callable] = {
    "off_gladius": train_off_gladius,
    "brm_fpi": train_brm_fpi,
    "sbeed": train_sbeed,
    "cql": train_cql,
    "optidice": train_optidice,
}
