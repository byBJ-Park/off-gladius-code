from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import gymnasium as gym


def stable_logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    max_x = np.max(x, axis=axis, keepdims=True)
    out = max_x + np.log(np.sum(np.exp(x - max_x), axis=axis, keepdims=True))
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out


def bellman_value(q: np.ndarray, temperature: float) -> np.ndarray:
    if temperature > 0:
        return temperature * stable_logsumexp(q / temperature, axis=1)
    return np.max(q, axis=1)


def softmax_rows(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def policy_probs_from_q(q_row: np.ndarray, temperature: float) -> np.ndarray:
    if temperature > 0:
        z = q_row / temperature
        z = z - np.max(z)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z)
    probs = np.zeros_like(q_row, dtype=np.float64)
    probs[int(np.argmax(q_row))] = 1.0
    return probs


def build_transition_arrays(env: gym.Env) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    p_sa = env.unwrapped.P

    max_branch = max(len(p_sa[s][a]) for s in range(n_states) for a in range(n_actions))
    probs = np.zeros((n_states, n_actions, max_branch), dtype=np.float64)
    next_states = np.zeros((n_states, n_actions, max_branch), dtype=np.int64)
    rewards = np.zeros((n_states, n_actions, max_branch), dtype=np.float64)
    dones = np.zeros((n_states, n_actions, max_branch), dtype=bool)

    for s in range(n_states):
        for a in range(n_actions):
            branches = p_sa[s][a]
            for b, (p, s_next, r, done) in enumerate(branches):
                probs[s, a, b] = p
                next_states[s, a, b] = s_next
                rewards[s, a, b] = r
                dones[s, a, b] = done
    return probs, next_states, rewards, dones


def soft_value_iteration(
    probs: np.ndarray,
    next_states: np.ndarray,
    rewards: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    temperature: float,
    tol: float = 1e-10,
    max_iters: int = 10000,
) -> Tuple[np.ndarray, int, float]:
    n_states, n_actions, _ = probs.shape
    q = np.zeros((n_states, n_actions), dtype=np.float64)

    for it in range(max_iters):
        v = bellman_value(q, temperature=temperature)
        target_next = np.where(dones, 0.0, v[next_states])
        q_new = np.sum(probs * (rewards + gamma * target_next), axis=2)
        delta = float(np.max(np.abs(q_new - q)))
        q = q_new
        if delta < tol:
            return q, it + 1, delta
    return q, max_iters, float(np.max(np.abs(q_new - q)))


def initial_state_distribution(env: gym.Env) -> np.ndarray:
    n_states = env.observation_space.n
    init = getattr(env.unwrapped, "initial_state_distrib", None)
    if init is None:
        out = np.zeros(n_states, dtype=np.float64)
        out[0] = 1.0
        return out

    init_arr = np.asarray(init, dtype=np.float64).reshape(-1)
    if init_arr.shape[0] != n_states:
        raise ValueError(
            f"initial_state_distrib has shape {init_arr.shape}, expected ({n_states},)"
        )
    total = float(init_arr.sum())
    if total <= 0:
        raise ValueError("initial_state_distrib must have positive mass")
    return init_arr / total


def exact_discounted_sa_occupancy(
    probs: np.ndarray,
    next_states: np.ndarray,
    dones: np.ndarray,
    policy_probs: np.ndarray,
    initial_state_dist: np.ndarray,
    gamma: float,
    horizon: int,
) -> np.ndarray:
    n_states, n_actions, max_branch = probs.shape
    if policy_probs.shape != (n_states, n_actions):
        raise ValueError(
            f"policy_probs must have shape {(n_states, n_actions)}, got {policy_probs.shape}"
        )
    if initial_state_dist.shape != (n_states,):
        raise ValueError(
            f"initial_state_dist must have shape {(n_states,)}, got {initial_state_dist.shape}"
        )
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1, got {horizon}")

    state_dist = initial_state_dist.astype(np.float64, copy=True)
    occupancy = np.zeros((n_states, n_actions), dtype=np.float64)
    normalizer = 0.0

    for h in range(horizon):
        sa_dist = state_dist[:, None] * policy_probs
        weight = gamma ** h
        occupancy += weight * sa_dist
        normalizer += weight * float(sa_dist.sum())

        next_state_dist = np.zeros(n_states, dtype=np.float64)
        for state in range(n_states):
            for action in range(n_actions):
                mass_sa = sa_dist[state, action]
                if mass_sa <= 0:
                    continue
                for branch in range(max_branch):
                    p = probs[state, action, branch]
                    if p <= 0:
                        continue
                    if not dones[state, action, branch]:
                        next_state_dist[next_states[state, action, branch]] += mass_sa * p
        state_dist = next_state_dist
        if float(state_dist.sum()) <= 0:
            break

    if normalizer <= 0:
        raise ValueError("discounted occupancy normalizer must be positive")
    return occupancy / normalizer


def exact_q_l2_metrics_under_policy(
    probs: np.ndarray,
    next_states: np.ndarray,
    dones: np.ndarray,
    q_eval: np.ndarray,
    q_reference: np.ndarray,
    q_policy: np.ndarray,
    gamma: float,
    policy_temperature: float,
    horizon: int,
    initial_state_dist: np.ndarray,
) -> Dict[str, Any]:
    if q_eval.shape != q_reference.shape or q_eval.shape != q_policy.shape:
        raise ValueError(
            "q_eval, q_reference, and q_policy must have the same shape, got "
            f"{q_eval.shape}, {q_reference.shape}, {q_policy.shape}"
        )

    n_states = q_policy.shape[0]
    policy = np.vstack(
        [policy_probs_from_q(q_policy[state], temperature=policy_temperature) for state in range(n_states)]
    )
    occupancy = exact_discounted_sa_occupancy(
        probs=probs,
        next_states=next_states,
        dones=dones,
        policy_probs=policy,
        initial_state_dist=initial_state_dist,
        gamma=gamma,
        horizon=horizon,
    )
    diff = q_eval - q_reference
    l2_sq = float(np.sum(occupancy * diff * diff))
    return {
        "policy_temperature": float(policy_temperature),
        "horizon": int(horizon),
        "l2_sq": l2_sq,
        "l2": float(np.sqrt(l2_sq)),
        "occupied_state_count": int((occupancy.sum(axis=1) > 0).sum()),
        "occupied_state_action_count": int((occupancy > 0).sum()),
    }
