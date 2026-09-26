#!/usr/bin/env python3
"""
Standalone FrozenLake Off-Gladius runner.

This file does not depend on any other local project modules. The only runtime
dependencies are standard Python packages plus:

    pip install numpy matplotlib gymnasium

or

    pip install numpy matplotlib gym

Example:

    python off_gladius_full.py --output_dir demo_off_gladius_run
"""

import argparse
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import platform
import shlex
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
except ImportError:
    try:
        import gym  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "This script requires either `gymnasium` or `gym`. "
            "Install one of them with `pip install gymnasium` or `pip install gym`."
        ) from exc

try:
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Polygon

    HAS_MATPLOTLIB = True
except ImportError:
    plt = None
    ScalarMappable = None
    Normalize = None
    Polygon = None
    HAS_MATPLOTLIB = False


SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR_NAME = "results"
_LEGACY_RESULTS_PREFIX = "results_"
_RESULT_MARKERS = ("q_true.npy", "q_est.npy", "summary.json", "setup.md")

DEFAULT_FROZENLAKE_8X8 = np.array(
    [
        list("SFFFFFFF"),
        list("FFFFFFFF"),
        list("FFFHFFFF"),
        list("FFFFFHFF"),
        list("FFFHFFFF"),
        list("FHHFFFHF"),
        list("FHFFHFHF"),
        list("FFFHFFFG"),
    ],
    dtype="<U1",
)


def add_bool_argument(
    parser: argparse.ArgumentParser,
    name: str,
    default: bool,
    help_text: str,
) -> None:
    positive_flag = f"--{name}"
    negative_flag = f"--no-{name}"
    parser.add_argument(positive_flag, dest=name, action="store_true", help=help_text)
    parser.add_argument(negative_flag, dest=name, action="store_false", help=f"Disable: {help_text}")
    parser.set_defaults(**{name: default})


def project_root() -> Path:
    return SCRIPT_DIR


def default_results_dir(run_name: str) -> str:
    return str(Path(RESULTS_DIR_NAME) / run_name)


def _looks_like_existing_results_dir(path: Path) -> bool:
    if path.name.startswith(_LEGACY_RESULTS_PREFIX):
        return True
    return any((path / marker).exists() for marker in _RESULT_MARKERS)


def resolve_results_dir(path_str: str) -> Path:
    candidate = Path(path_str).expanduser()
    if candidate.is_absolute():
        return candidate

    root = project_root()
    repo_relative = root / candidate

    if candidate.parts and candidate.parts[0] == RESULTS_DIR_NAME:
        return repo_relative

    if repo_relative.exists() and _looks_like_existing_results_dir(repo_relative):
        return repo_relative

    return root / RESULTS_DIR_NAME / candidate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run tabular FrozenLake Off-Gladius with transition-level alternating "
            "xi/Q updates on the smoothed Bellman residual objective."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--train_temperature", type=float, default=1.0)
    parser.add_argument("--dataset_policy_temperature", type=float, default=0.0)

    parser.add_argument("--n_total_trajectories", type=int, default=20000)
    parser.add_argument("--expert_ratio", type=float, default=0.30)
    parser.add_argument("--epsilon", type=float, default=0.2)
    add_bool_argument(
        parser,
        name="explore_non_greedy_only",
        default=True,
        help_text="If true, epsilon exploration chooses uniformly from non-greedy actions only.",
    )

    parser.add_argument(
        "--train_steps",
        type=int,
        default=30000,
        help="Number of ascent-descent iterations.",
    )
    parser.add_argument(
        "--xi_steps_per_q",
        type=int,
        default=1,
        help="Number of xi updates per Q update.",
    )
    parser.add_argument(
        "--batch_trans",
        type=int,
        default=2048,
        help="Transition batch size for both the xi and Q updates.",
    )
    parser.add_argument("--lr_q", type=float, default=3e-4)
    parser.add_argument("--lr_xi", type=float, default=3e-4)
    parser.add_argument(
        "--init_q_from",
        type=str,
        default="",
        help=(
            "Optional warm-start source for Q. Accepts a q_est.npy path, a result "
            "directory containing q_est.npy, or a summary.json path."
        ),
    )
    parser.add_argument(
        "--init_q_mode",
        type=str,
        default="auto",
        choices=["auto", "zeros", "from_file", "soft_vi_train", "soft_vi_data"],
        help=(
            "How to initialize Q before Off-Gladius training. "
            "'auto' is the default: use --init_q_from when provided, otherwise "
            "initialize from exact soft value iteration at --train_temperature. "
            "'soft_vi_train' initializes from exact soft value iteration at "
            "--train_temperature. "
            "'soft_vi_data' initializes from exact soft value iteration at "
            "--dataset_policy_temperature."
        ),
    )
    parser.add_argument(
        "--init_xi_mode",
        type=str,
        default="empirical_vnext_mean",
        choices=["zeros", "empirical_vnext_mean"],
        help=(
            "How to initialize xi when Q is initialized from file or soft VI. "
            "'empirical_vnext_mean' fits xi(s,a) to the dataset mean of V^Q(s')."
        ),
    )
    parser.add_argument(
        "--q_objective_transform",
        type=str,
        default="raw",
        choices=["raw", "abs"],
        help=(
            "Transformation applied to the per-transition Q objective "
            "td^2 - gamma^2 * correction^2 before averaging. "
            "'abs' optimizes mean(abs(td^2 - gamma^2 * correction^2))."
        ),
    )
    parser.add_argument(
        "--grad_clip",
        type=float,
        default=10.0,
        help="Elementwise gradient clipping threshold.",
    )
    parser.add_argument(
        "--param_clip",
        type=float,
        default=200.0,
        help="Elementwise parameter clipping threshold for Q and xi tables.",
    )
    parser.add_argument("--coverage_eval_episodes", type=int, default=2000)
    parser.add_argument(
        "--policy_eval_episodes",
        type=int,
        default=2000,
        help="Episodes used to evaluate learned/reference policies under rollout control.",
    )
    parser.add_argument(
        "--policy_eval_temperatures",
        type=float,
        nargs="*",
        default=[0.2, 0.1, 0.0],
        help="Additional deployment temperatures for evaluating the learned Q policy.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=default_results_dir("frozenlake_off_gladius_temp1_train_temp0mix_30_70_eps02_steps30k"),
        help="Output directory. Relative paths are stored under a local results/ folder.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.gamma <= 1.0:
        raise ValueError(f"gamma must be in [0,1], got {args.gamma}")
    if args.train_temperature < 0.0:
        raise ValueError(f"train_temperature must be non-negative, got {args.train_temperature}")
    if args.dataset_policy_temperature < 0.0:
        raise ValueError(
            "dataset_policy_temperature must be non-negative, "
            f"got {args.dataset_policy_temperature}"
        )
    if not 0.0 <= args.expert_ratio <= 1.0:
        raise ValueError(f"expert_ratio must be in [0,1], got {args.expert_ratio}")
    if not 0.0 <= args.epsilon <= 1.0:
        raise ValueError(f"epsilon must be in [0,1], got {args.epsilon}")
    if args.n_total_trajectories < 1:
        raise ValueError(f"n_total_trajectories must be at least 1, got {args.n_total_trajectories}")
    if args.train_steps < 1:
        raise ValueError(f"train_steps must be at least 1, got {args.train_steps}")
    if args.xi_steps_per_q < 1:
        raise ValueError(f"xi_steps_per_q must be at least 1, got {args.xi_steps_per_q}")
    if args.batch_trans < 1:
        raise ValueError(f"batch_trans must be at least 1, got {args.batch_trans}")
    if args.lr_q <= 0.0:
        raise ValueError(f"lr_q must be positive, got {args.lr_q}")
    if args.lr_xi <= 0.0:
        raise ValueError(f"lr_xi must be positive, got {args.lr_xi}")
    if args.coverage_eval_episodes < 1:
        raise ValueError(
            "coverage_eval_episodes must be at least 1, "
            f"got {args.coverage_eval_episodes}"
        )
    if args.policy_eval_episodes < 1:
        raise ValueError(
            "policy_eval_episodes must be at least 1, "
            f"got {args.policy_eval_episodes}"
        )
    if args.init_q_mode == "from_file" and not args.init_q_from:
        raise ValueError("--init_q_mode from_file requires --init_q_from")
    if args.init_q_mode in {"soft_vi_train", "soft_vi_data"} and args.init_q_from:
        raise ValueError(
            "--init_q_from cannot be combined with --init_q_mode "
            "soft_vi_train or soft_vi_data"
        )
    if args.init_q_mode == "zeros" and args.init_q_from:
        raise ValueError(
            "--init_q_from cannot be combined with --init_q_mode zeros. "
            "Use --init_q_mode auto or from_file instead."
        )
    for temperature in args.policy_eval_temperatures:
        if float(temperature) < 0.0:
            raise ValueError(f"policy_eval_temperatures must be non-negative, got {temperature}")


def stable_logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    max_x = np.max(x, axis=axis, keepdims=True)
    out = max_x + np.log(np.sum(np.exp(x - max_x), axis=axis, keepdims=True))
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out


def env_reset_with_seed(env: gym.Env, seed: int) -> int:
    try:
        reset_out = env.reset(seed=seed)
    except TypeError:
        if hasattr(env, "seed"):
            env.seed(seed)
        reset_out = env.reset()

    if isinstance(reset_out, tuple):
        state = reset_out[0]
    else:
        state = reset_out
    return int(state)


def env_step_compat(env: gym.Env, action: int) -> Tuple[int, float, bool, bool]:
    step_out = env.step(action)
    if len(step_out) == 5:
        next_state, reward, terminated, truncated, _info = step_out
        return int(next_state), float(reward), bool(terminated), bool(truncated)
    if len(step_out) == 4:
        next_state, reward, done, _info = step_out
        return int(next_state), float(reward), bool(done), False
    raise ValueError(f"Unexpected env.step output length: {len(step_out)}")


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


def format_temperature_key(temperature: float) -> str:
    return "temp_" + np.format_float_positional(float(temperature), trim="-")


def unique_temperatures(temperatures: List[float]) -> List[float]:
    out: List[float] = []
    for temperature in temperatures:
        value = float(temperature)
        if value < 0:
            raise ValueError(f"temperature must be non-negative, got {value}")
        if any(np.isclose(value, existing) for existing in out):
            continue
        out.append(value)
    return out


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


@dataclass
class Trajectory:
    states: List[int]
    actions: List[int]
    rewards: List[float]
    next_states: List[int]
    discounted_return: float
    source: str
    dones: List[bool] = field(default_factory=list)


def discounted_return(rewards: List[float], gamma: float) -> float:
    total = 0.0
    discount = 1.0
    for reward in rewards:
        total += discount * float(reward)
        discount *= gamma
    return total


def success_rate_from_trajs(trajectories: List[Trajectory]) -> float:
    if len(trajectories) == 0:
        return 0.0
    successes = 0
    for traj in trajectories:
        if any(reward > 0 for reward in traj.rewards):
            successes += 1
    return successes / len(trajectories)


def collect_expert_trajectories(
    env: gym.Env,
    q_star: np.ndarray,
    num_episodes: int,
    gamma: float,
    seed: int,
    temperature: float,
) -> List[Trajectory]:
    trajectories: List[Trajectory] = []
    rng = np.random.default_rng(seed)
    action_ids = np.arange(env.action_space.n)

    for ep in range(num_episodes):
        state = env_reset_with_seed(env, seed + ep)
        states: List[int] = []
        actions: List[int] = []
        rewards: List[float] = []
        next_states: List[int] = []
        dones: List[bool] = []

        terminated = False
        truncated = False
        while not (terminated or truncated):
            probs = policy_probs_from_q(q_star[state], temperature=temperature)
            action = int(rng.choice(action_ids, p=probs))
            next_state, reward, terminated, truncated = env_step_compat(env, action)
            states.append(int(state))
            actions.append(action)
            rewards.append(float(reward))
            next_states.append(int(next_state))
            dones.append(bool(terminated))
            state = next_state

        trajectories.append(
            Trajectory(
                states=states,
                actions=actions,
                rewards=rewards,
                next_states=next_states,
                dones=dones,
                discounted_return=discounted_return(rewards, gamma),
                source="expert",
            )
        )
    return trajectories


def collect_epsilon_greedy_behavior_trajectories(
    env: gym.Env,
    q_star: np.ndarray,
    num_episodes: int,
    gamma: float,
    seed: int,
    epsilon: float,
    temperature: float,
    explore_non_greedy_only: bool = True,
) -> Tuple[List[Trajectory], Dict[str, Any]]:
    if epsilon < 0 or epsilon > 1:
        raise ValueError(f"epsilon must be in [0,1], got {epsilon}")

    rng = np.random.default_rng(seed)
    trajectories: List[Trajectory] = []
    n_actions = env.action_space.n
    action_ids = np.arange(n_actions)

    total_steps = 0
    greedy_action_steps = 0
    exploratory_choice_steps = 0

    for ep in range(num_episodes):
        state = env_reset_with_seed(env, seed + ep)
        states: List[int] = []
        actions: List[int] = []
        rewards: List[float] = []
        next_states: List[int] = []
        dones: List[bool] = []

        terminated = False
        truncated = False
        while not (terminated or truncated):
            expert_probs = policy_probs_from_q(q_star[state], temperature=temperature)
            expert_action = int(rng.choice(action_ids, p=expert_probs))

            do_explore = bool(rng.random() < epsilon)
            if do_explore:
                exploratory_choice_steps += 1
                if explore_non_greedy_only:
                    candidates = [action for action in range(n_actions) if action != expert_action]
                    action = int(rng.choice(candidates))
                else:
                    action = int(rng.integers(low=0, high=n_actions))
            else:
                action = expert_action

            if action == expert_action:
                greedy_action_steps += 1
            total_steps += 1

            next_state, reward, terminated, truncated = env_step_compat(env, action)
            states.append(int(state))
            actions.append(action)
            rewards.append(float(reward))
            next_states.append(int(next_state))
            dones.append(bool(terminated))
            state = next_state

        trajectories.append(
            Trajectory(
                states=states,
                actions=actions,
                rewards=rewards,
                next_states=next_states,
                dones=dones,
                discounted_return=discounted_return(rewards, gamma),
                source="epsilon_greedy_behavior",
            )
        )

    behavior_stats = {
        "epsilon": float(epsilon),
        "explore_non_greedy_only": bool(explore_non_greedy_only),
        "total_steps": int(total_steps),
        "greedy_action_steps": int(greedy_action_steps),
        "exploratory_choice_steps": int(exploratory_choice_steps),
        "greedy_action_fraction": float(greedy_action_steps / max(total_steps, 1)),
        "exploratory_choice_fraction": float(exploratory_choice_steps / max(total_steps, 1)),
    }
    return trajectories, behavior_stats


def build_transition_dataset(
    trajectories: List[Trajectory],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    trans_s: List[int] = []
    trans_a: List[int] = []
    trans_r: List[float] = []
    trans_s_next: List[int] = []
    trans_done: List[bool] = []

    for traj in trajectories:
        if len(traj.dones) == len(traj.states):
            traj_dones = traj.dones
        else:
            fallback_dones = [False] * max(len(traj.states) - 1, 0)
            if traj.states:
                fallback_dones.append(True)
            traj_dones = fallback_dones

        for state, action, reward, next_state, done in zip(
            traj.states,
            traj.actions,
            traj.rewards,
            traj.next_states,
            traj_dones,
        ):
            trans_s.append(int(state))
            trans_a.append(int(action))
            trans_r.append(float(reward))
            trans_s_next.append(int(next_state))
            trans_done.append(bool(done))

    return (
        np.asarray(trans_s, dtype=np.int64),
        np.asarray(trans_a, dtype=np.int64),
        np.asarray(trans_r, dtype=np.float64),
        np.asarray(trans_s_next, dtype=np.int64),
        np.asarray(trans_done, dtype=bool),
    )


def resolve_q_init_path(path_str: str) -> Path:
    candidate = resolve_results_dir(path_str)
    if candidate.is_dir():
        path = candidate / "q_est.npy"
    elif candidate.name == "summary.json":
        path = candidate.parent / "q_est.npy"
    else:
        path = candidate
    if not path.exists():
        raise FileNotFoundError(f"warm-start Q file not found: {path}")
    return path


def effective_init_q_mode(requested_mode: str, init_q_from: str) -> str:
    if requested_mode == "auto":
        return "from_file" if init_q_from else "soft_vi_train"
    return requested_mode


def empirical_xi_from_q(
    q_table: np.ndarray,
    trans_s: np.ndarray,
    trans_a: np.ndarray,
    trans_s_next: np.ndarray,
    trans_done: np.ndarray,
    temperature: float,
    n_states: int,
    n_actions: int,
) -> np.ndarray:
    q_next = q_table[trans_s_next]
    next_v_raw = bellman_value(q_next, temperature=temperature)
    next_v = np.where(trans_done, 0.0, next_v_raw)

    xi_table = np.zeros((n_states, n_actions), dtype=np.float64)
    counts = np.zeros((n_states, n_actions), dtype=np.float64)
    np.add.at(xi_table, (trans_s, trans_a), next_v)
    np.add.at(counts, (trans_s, trans_a), 1.0)

    supported = counts > 0
    xi_table[supported] /= counts[supported]
    return xi_table


def build_initial_tables(
    init_q_mode: str,
    init_q_from: str,
    init_xi_mode: str,
    q_true_train: np.ndarray,
    q_true_data: np.ndarray,
    trans_s: np.ndarray,
    trans_a: np.ndarray,
    trans_s_next: np.ndarray,
    trans_done: np.ndarray,
    train_temperature: float,
    dataset_policy_temperature: float,
    n_states: int,
    n_actions: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
    effective_mode = effective_init_q_mode(init_q_mode, init_q_from)
    q_init: Optional[np.ndarray] = None
    xi_init: Optional[np.ndarray] = None
    init_q_path = ""
    soft_vi_reference: Optional[str] = None
    soft_vi_temperature: Optional[float] = None

    if effective_mode == "from_file":
        init_q_path_obj = resolve_q_init_path(init_q_from)
        init_q_path = str(init_q_path_obj)
        q_init = np.asarray(np.load(init_q_path_obj), dtype=np.float64)
    elif effective_mode == "soft_vi_train":
        q_init = np.asarray(q_true_train, dtype=np.float64).copy()
        soft_vi_reference = "train_temperature"
        soft_vi_temperature = float(train_temperature)
    elif effective_mode == "soft_vi_data":
        q_init = np.asarray(q_true_data, dtype=np.float64).copy()
        soft_vi_reference = "dataset_policy_temperature"
        soft_vi_temperature = float(dataset_policy_temperature)
    elif effective_mode != "zeros":
        raise ValueError(f"Unsupported effective init_q_mode: {effective_mode}")

    if q_init is not None:
        if init_xi_mode == "empirical_vnext_mean":
            xi_init = empirical_xi_from_q(
                q_table=q_init,
                trans_s=trans_s,
                trans_a=trans_a,
                trans_s_next=trans_s_next,
                trans_done=trans_done,
                temperature=train_temperature,
                n_states=n_states,
                n_actions=n_actions,
            )
        else:
            xi_init = np.zeros((n_states, n_actions), dtype=np.float64)

    init_info = {
        "requested_mode": init_q_mode,
        "effective_mode": effective_mode,
        "has_q_init": bool(q_init is not None),
        "from_path": init_q_path,
        "soft_vi_reference": soft_vi_reference,
        "soft_vi_temperature": soft_vi_temperature,
        "init_xi_mode": init_xi_mode,
    }
    return q_init, xi_init, init_info


def next_value_and_policy_grad(
    q_next: np.ndarray,
    done_mask: np.ndarray,
    temperature: float,
) -> Tuple[np.ndarray, np.ndarray]:
    next_v_raw = bellman_value(q_next, temperature=temperature)
    next_v = np.where(done_mask, 0.0, next_v_raw)

    if temperature > 0:
        next_grad = softmax_rows(q_next / temperature)
    else:
        next_grad = np.zeros_like(q_next)
        argmax_actions = np.argmax(q_next, axis=1)
        next_grad[np.arange(q_next.shape[0]), argmax_actions] = 1.0

    next_grad = next_grad * (~done_mask)[:, None]
    return next_v, next_grad


class AdamState:
    def __init__(
        self,
        shape: Tuple[int, ...],
        lr: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = np.zeros(shape, dtype=np.float64)
        self.v = np.zeros(shape, dtype=np.float64)
        self.t = 0

    def step(self, param: np.ndarray, grad: np.ndarray) -> np.ndarray:
        self.t += 1
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (grad * grad)
        m_hat = self.m / (1.0 - self.beta1 ** self.t)
        v_hat = self.v / (1.0 - self.beta2 ** self.t)
        return param - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def train_off_gladius(
    trajectories: List[Trajectory],
    n_states: int,
    n_actions: int,
    gamma: float,
    temperature: float,
    lr_q: float,
    lr_xi: float,
    steps: int,
    xi_steps_per_q: int,
    batch_trans: int,
    seed: int,
    q_objective_transform: str,
    grad_clip: float,
    param_clip: float,
    q_init: Optional[np.ndarray] = None,
    xi_init: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if steps < 1:
        raise ValueError(f"train_steps must be at least 1, got {steps}")
    if xi_steps_per_q < 1:
        raise ValueError(f"xi_steps_per_q must be at least 1, got {xi_steps_per_q}")
    if batch_trans < 1:
        raise ValueError(f"batch_trans must be at least 1, got {batch_trans}")

    trans_s, trans_a, trans_r, trans_s_next, trans_done = build_transition_dataset(trajectories)
    n_trans = trans_s.shape[0]
    if n_trans == 0:
        raise ValueError("offline dataset must contain at least one transition")

    if q_init is None:
        q_table = np.zeros((n_states, n_actions), dtype=np.float64)
    else:
        q_table = np.asarray(q_init, dtype=np.float64).copy()
        if q_table.shape != (n_states, n_actions):
            raise ValueError(
                f"q_init must have shape {(n_states, n_actions)}, got {q_table.shape}"
            )

    if xi_init is None:
        xi_table = np.zeros((n_states, n_actions), dtype=np.float64)
    else:
        xi_table = np.asarray(xi_init, dtype=np.float64).copy()
        if xi_table.shape != (n_states, n_actions):
            raise ValueError(
                f"xi_init must have shape {(n_states, n_actions)}, got {xi_table.shape}"
            )

    q_init_norm = float(np.linalg.norm(q_table))
    xi_init_norm = float(np.linalg.norm(xi_table))

    adam_q = AdamState(shape=q_table.shape, lr=lr_q)
    adam_xi = AdamState(shape=xi_table.shape, lr=lr_xi)
    rng = np.random.default_rng(seed)

    counts = np.zeros((n_states, n_actions), dtype=np.int64)
    np.add.at(counts, (trans_s, trans_a), 1)

    q_objective_logs: List[Tuple[int, float]] = []
    q_objective_raw_logs: List[Tuple[int, float]] = []
    td_loss_logs: List[Tuple[int, float]] = []
    xi_loss_logs: List[Tuple[int, float]] = []
    q_grad_norm_logs: List[Tuple[int, float]] = []
    xi_grad_norm_logs: List[Tuple[int, float]] = []

    last_q_objective = float("nan")
    last_q_objective_raw = float("nan")
    last_td_loss = float("nan")
    last_xi_loss = float("nan")
    last_q_grad_norm = float("nan")
    last_xi_grad_norm = float("nan")

    for step in range(1, steps + 1):
        for _ in range(xi_steps_per_q):
            xi_idx = rng.integers(low=0, high=n_trans, size=batch_trans)
            s_b = trans_s[xi_idx]
            a_b = trans_a[xi_idx]
            s_next_b = trans_s_next[xi_idx]
            done_b = trans_done[xi_idx]

            q_next = q_table[s_next_b]
            next_v, _ = next_value_and_policy_grad(
                q_next=q_next,
                done_mask=done_b,
                temperature=temperature,
            )
            diff = next_v - xi_table[s_b, a_b]
            last_xi_loss = float(np.mean(diff * diff))

            grad_xi = np.zeros_like(xi_table)
            np.add.at(grad_xi, (s_b, a_b), -(2.0 / batch_trans) * diff)
            grad_xi = np.clip(grad_xi, -grad_clip, grad_clip)
            last_xi_grad_norm = float(np.linalg.norm(grad_xi))
            xi_table = adam_xi.step(xi_table, grad_xi)
            xi_table = np.clip(xi_table, -param_clip, param_clip)

        q_idx = rng.integers(low=0, high=n_trans, size=batch_trans)
        s_b = trans_s[q_idx]
        a_b = trans_a[q_idx]
        r_b = trans_r[q_idx]
        s_next_b = trans_s_next[q_idx]
        done_b = trans_done[q_idx]

        q_sa = q_table[s_b, a_b]
        q_next = q_table[s_next_b]
        next_v, next_grad = next_value_and_policy_grad(
            q_next=q_next,
            done_mask=done_b,
            temperature=temperature,
        )
        xi_sa = xi_table[s_b, a_b]

        diff = next_v - xi_sa
        td = r_b + gamma * next_v - q_sa
        last_td_loss = float(np.mean(td * td))
        sample_objective = td * td - (gamma * gamma) * (diff * diff)
        last_q_objective_raw = float(np.mean(sample_objective))
        if q_objective_transform == "abs":
            weights = np.sign(sample_objective)
            last_q_objective = float(np.mean(np.abs(sample_objective)))
        else:
            weights = np.ones_like(sample_objective)
            last_q_objective = last_q_objective_raw

        grad_q = np.zeros_like(q_table)
        np.add.at(grad_q, (s_b, a_b), -(2.0 / batch_trans) * weights * td)
        next_coeff = (2.0 / batch_trans) * weights * (gamma * td - (gamma * gamma) * diff)
        np.add.at(grad_q, s_next_b, next_coeff[:, None] * next_grad)

        grad_q = np.clip(grad_q, -grad_clip, grad_clip)
        last_q_grad_norm = float(np.linalg.norm(grad_q))
        q_table = adam_q.step(q_table, grad_q)
        q_table = np.clip(q_table, -param_clip, param_clip)

        if step % 100 == 0 or step == 1:
            q_objective_logs.append((step, last_q_objective))
            q_objective_raw_logs.append((step, last_q_objective_raw))
            td_loss_logs.append((step, last_td_loss))
            xi_loss_logs.append((step, last_xi_loss))
            q_grad_norm_logs.append((step, last_q_grad_norm))
            xi_grad_norm_logs.append((step, last_xi_grad_norm))

    train_logs = {
        "q_objective": q_objective_logs,
        "q_objective_raw": q_objective_raw_logs,
        "td_loss": td_loss_logs,
        "xi_loss": xi_loss_logs,
        "q_grad_norm": q_grad_norm_logs,
        "xi_grad_norm": xi_grad_norm_logs,
        "iterations_completed": int(steps),
        "xi_steps_per_q": int(xi_steps_per_q),
        "q_objective_transform": q_objective_transform,
        "supported_state_action_count": int((counts > 0).sum()),
        "n_transitions": int(n_trans),
        "q_init_norm": q_init_norm,
        "xi_init_norm": xi_init_norm,
        "final_q_objective": float(last_q_objective),
        "final_q_objective_raw": float(last_q_objective_raw),
        "final_td_loss": float(last_td_loss),
        "final_xi_loss": float(last_xi_loss),
        "final_q_grad_norm": float(last_q_grad_norm),
        "final_xi_grad_norm": float(last_xi_grad_norm),
    }
    return q_table, xi_table, train_logs


def evaluate_expert_coverage(
    env: gym.Env,
    q_star: np.ndarray,
    episodes: int,
    seed: int,
    temperature: float,
) -> Tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    n_states = env.observation_space.n
    counts = np.zeros(n_states, dtype=np.int64)
    action_ids = np.arange(env.action_space.n)
    success = 0

    for ep in range(episodes):
        state = env_reset_with_seed(env, seed + ep)
        counts[state] += 1
        terminated = False
        truncated = False
        while not (terminated or truncated):
            probs = policy_probs_from_q(q_star[state], temperature=temperature)
            action = int(rng.choice(action_ids, p=probs))
            next_state, reward, terminated, truncated = env_step_compat(env, action)
            counts[next_state] += 1
            success += int(reward > 0)
            state = next_state

    covered_states = counts > 0
    success_rate = success / episodes
    return covered_states, success_rate


def to_python_types(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): to_python_types(v) for k, v in x.items()}
    if isinstance(x, list):
        return [to_python_types(v) for v in x]
    if isinstance(x, tuple):
        return [to_python_types(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def evaluate_q_policy_rollouts(
    env: gym.Env,
    q_values: np.ndarray,
    episodes: int,
    seed: int,
    gamma: float,
    policy_temperature: float,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    action_ids = np.arange(n_actions)
    counts = np.zeros(n_states, dtype=np.int64)
    returns: List[float] = []
    episode_lengths: List[int] = []
    successes = 0

    for ep in range(episodes):
        state = env_reset_with_seed(env, seed + ep)
        counts[state] += 1
        rewards: List[float] = []
        terminated = False
        truncated = False
        steps = 0

        while not (terminated or truncated):
            probs = policy_probs_from_q(q_values[state], temperature=policy_temperature)
            action = int(rng.choice(action_ids, p=probs))
            next_state, reward, terminated, truncated = env_step_compat(env, action)
            counts[next_state] += 1
            rewards.append(float(reward))
            steps += 1
            state = next_state

        returns.append(discounted_return(rewards, gamma))
        episode_lengths.append(steps)
        successes += int(any(reward > 0 for reward in rewards))

    returns_arr = np.asarray(returns, dtype=np.float64)
    lengths_arr = np.asarray(episode_lengths, dtype=np.float64)
    start_policy = policy_probs_from_q(q_values[0], temperature=policy_temperature)
    greedy_actions = np.argmax(q_values, axis=1)

    return {
        "policy_temperature": float(policy_temperature),
        "episodes": int(episodes),
        "success_rate": float(successes / max(episodes, 1)),
        "mean_discounted_return": float(returns_arr.mean()),
        "std_discounted_return": float(returns_arr.std()),
        "min_discounted_return": float(returns_arr.min()),
        "max_discounted_return": float(returns_arr.max()),
        "mean_episode_length": float(lengths_arr.mean()),
        "covered_states_count": int((counts > 0).sum()),
        "start_state_action_probs": to_python_types(start_policy),
        "greedy_start_action": int(greedy_actions[0]),
    }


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


def _plot_sa_triangle_diff_map(
    abs_diff: np.ndarray,
    covered_states: np.ndarray,
    covered_only: bool,
    out_path: Path,
    map_desc: Optional[np.ndarray] = None,
) -> None:
    if not HAS_MATPLOTLIB:
        raise RuntimeError("matplotlib is not available")

    n_states, n_actions = abs_diff.shape
    side = int(np.sqrt(n_states))
    if side * side != n_states:
        raise ValueError(f"Expected square grid state-space, got n_states={n_states}")
    if n_actions != 4:
        raise ValueError(f"Expected 4 actions for triangle map, got n_actions={n_actions}")

    if map_desc is None:
        if side == 8:
            map_desc_use = DEFAULT_FROZENLAKE_8X8.copy()
        else:
            map_desc_use = np.full((side, side), "F", dtype="<U1")
            map_desc_use[0, 0] = "S"
            map_desc_use[side - 1, side - 1] = "G"
    else:
        map_desc_use = np.asarray(map_desc).astype(str)
        if map_desc_use.shape != (side, side):
            raise ValueError(f"map_desc shape must be ({side}, {side}), got {map_desc_use.shape}")

    fig, ax = plt.subplots(figsize=(8.5, 8))
    cmap = plt.cm.magma

    def format_triangle_value(value: float) -> str:
        return f"{float(value):.3g}"

    def text_color_from_face(face_rgba: Tuple[float, float, float, float]) -> str:
        red, green, blue, _alpha = face_rgba
        luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
        return "black" if luminance > 0.55 else "white"

    if covered_only:
        vals = abs_diff[covered_states]
        vmax = float(np.max(vals)) if vals.size > 0 else float(np.max(abs_diff))
    else:
        vmax = float(np.max(abs_diff))
    vmax = max(vmax, 1e-12)
    norm = Normalize(vmin=0.0, vmax=vmax)

    for state in range(n_states):
        row = state // side
        col = state % side

        covered = bool(covered_states[state])
        x0, x1 = float(col), float(col + 1)
        y0, y1 = float(row), float(row + 1)
        cx, cy = col + 0.5, row + 0.5

        tri_vertices = {
            0: [(x0, y0), (x0, y1), (cx, cy)],
            1: [(x0, y1), (x1, y1), (cx, cy)],
            2: [(x1, y0), (x1, y1), (cx, cy)],
            3: [(x0, y0), (x1, y0), (cx, cy)],
        }

        for action in range(n_actions):
            if covered_only and not covered:
                face = "lightgray"
                show_value = False
            else:
                face = cmap(norm(abs_diff[state, action]))
                show_value = True

            triangle = Polygon(
                tri_vertices[action],
                closed=True,
                facecolor=face,
                edgecolor="white",
                linewidth=0.7,
            )
            ax.add_patch(triangle)

            if show_value:
                vx = float(np.mean([point[0] for point in tri_vertices[action]]))
                vy = float(np.mean([point[1] for point in tri_vertices[action]]))
                ax.text(
                    vx,
                    vy,
                    format_triangle_value(abs_diff[state, action]),
                    ha="center",
                    va="center",
                    fontsize=4.9,
                    fontweight="bold",
                    color=text_color_from_face(face),
                    zorder=7,
                )

        tile = map_desc_use[row, col]
        if tile == "S":
            ax.text(
                cx,
                cy,
                "S",
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="white",
                bbox=dict(
                    boxstyle="circle,pad=0.22",
                    facecolor="black",
                    edgecolor="deepskyblue",
                    linewidth=1.2,
                    alpha=0.65,
                ),
                zorder=6,
            )
        elif tile == "G":
            ax.text(
                cx,
                cy,
                "G",
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="white",
                bbox=dict(
                    boxstyle="circle,pad=0.22",
                    facecolor="black",
                    edgecolor="limegreen",
                    linewidth=1.2,
                    alpha=0.65,
                ),
                zorder=6,
            )
        elif tile == "H":
            ax.text(
                cx,
                cy,
                "H",
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="white",
                bbox=dict(
                    boxstyle="round,pad=0.18",
                    facecolor="black",
                    edgecolor="crimson",
                    linewidth=1.2,
                    alpha=0.65,
                ),
                zorder=6,
            )

    for gridline in range(side + 1):
        ax.plot([0, side], [gridline, gridline], color="black", linewidth=0.35, alpha=0.35)
        ax.plot([gridline, gridline], [0, side], color="black", linewidth=0.35, alpha=0.35)

    ax.set_xlim(0, side)
    ax.set_ylim(side, 0)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(side) + 0.5)
    ax.set_yticks(np.arange(side) + 0.5)
    ax.set_xticklabels([str(i) for i in range(side)])
    ax.set_yticklabels([str(i) for i in range(side)])
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    if covered_only:
        ax.set_title("Per-(state,action) |Q_est - Q_true| (Covered States)")
    else:
        ax.set_title("Per-(state,action) |Q_est - Q_true| (All States)")

    colorbar_map = ScalarMappable(norm=norm, cmap=cmap)
    colorbar_map.set_array([])
    colorbar = fig.colorbar(colorbar_map, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("|Q_est - Q_true|")

    fig.text(
        0.5,
        0.045,
        "Triangle orientation: Up=action 3, Right=2, Down=1, Left=0",
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.5,
        0.025,
        "Triangle labels: |Q_est - Q_true| with 3 significant digits",
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.5,
        0.015,
        "Cell markers: S=start, G=goal, H=failure (hole)",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def make_qdiff_plots(
    q_true: np.ndarray,
    q_est: np.ndarray,
    covered_states: np.ndarray,
    out_dir: Path,
    map_desc: Optional[np.ndarray] = None,
) -> Tuple[Optional[Path], Optional[Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not HAS_MATPLOTLIB:
        print(
            "matplotlib is not installed; skipping Q-difference plots.",
            file=sys.stderr,
        )
        return None, None

    abs_diff = np.abs(q_est - q_true)

    path_all = out_dir / "frozenlake_qdiff_all_states.png"
    _plot_sa_triangle_diff_map(
        abs_diff=abs_diff,
        covered_states=covered_states,
        covered_only=False,
        out_path=path_all,
        map_desc=map_desc,
    )

    path_cov = out_dir / "frozenlake_qdiff_covered_states.png"
    _plot_sa_triangle_diff_map(
        abs_diff=abs_diff,
        covered_states=covered_states,
        covered_only=True,
        out_path=path_cov,
        map_desc=map_desc,
    )

    return path_all, path_cov


def _plot_q_table_quad(
    ax,
    q_table: np.ndarray,
    title: str,
    cmap: str,
    is_diff: bool = False,
    is_qstar: bool = False,
) -> None:
    """Render one (side, side, 4) Q-table panel with per-action quad triangles."""
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors

    side = q_table.shape[0]
    ax.set_title(title, fontsize=14, pad=10)
    ax.set_xlim(0, side)
    ax.set_ylim(side, 0)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(side + 1))
    ax.set_yticks(np.arange(side + 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(length=0)
    ax.grid(color="black", linestyle="-", linewidth=2)

    if is_diff:
        vmax = float(np.max(np.abs(q_table)))
        vmin = -vmax
        norm = mcolors.TwoSlopeNorm(vmin=vmin if vmax else -1e-5, vcenter=0, vmax=vmax if vmax else 1e-5)
    elif is_qstar:
        non_zero = q_table[q_table != 0]
        vmin, vmax = (float(non_zero.min()), float(non_zero.max())) if non_zero.size else (0.0, 1.0)
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax) if vmin != vmax else mcolors.Normalize(vmin - 0.1, vmax + 0.1)
    else:
        vmin, vmax = float(q_table.min()), float(q_table.max())
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax) if vmin != vmax else mcolors.Normalize(vmin - 1, vmax + 1)

    m = cm.ScalarMappable(norm=norm, cmap=cmap)

    for row in range(side):
        for col in range(side):
            q_vals = q_table[row, col]
            best_action = int(np.argmax(q_vals))
            all_zero = bool(np.all(q_vals == 0))
            cx, cy = col + 0.5, row + 0.5
            tl, tr, bl, br = (col, row), (col + 1, row), (col, row + 1), (col + 1, row + 1)

            # action mapping: 0=Left, 1=Down, 2=Right, 3=Up
            triangles = [
                ([tl, bl, (cx, cy)], q_vals[0], 0, col + 0.22, row + 0.5),
                ([bl, br, (cx, cy)], q_vals[1], 1, col + 0.5, row + 0.78),
                ([br, tr, (cx, cy)], q_vals[2], 2, col + 0.78, row + 0.5),
                ([tr, tl, (cx, cy)], q_vals[3], 3, col + 0.5, row + 0.22),
            ]

            for pts, val, action_idx, tx, ty in triangles:
                if is_qstar and all_zero and val == 0:
                    color = (0.3, 0.3, 0.3, 1.0)
                else:
                    color = m.to_rgba(val)

                is_best = (action_idx == best_action) and not all_zero
                edgecolor = "red" if is_best else "black"
                linewidth = 2.5 if is_best else 0.5
                zorder = 2 if is_best else 1

                poly = Polygon(pts, closed=True, facecolor=color, edgecolor=edgecolor, linewidth=linewidth, zorder=zorder)
                ax.add_patch(poly)

                red, green, blue, _alpha = mcolors.to_rgba(color)
                luminance = 0.299 * red + 0.587 * green + 0.114 * blue
                txt_color = "white" if luminance < 0.5 else "black"
                if is_best:
                    txt_color = "red" if luminance >= 0.5 else "yellow"
                weight = "bold" if is_best else "normal"
                txt_val = f"{val:.1e}" if (abs(val) < 0.01 and val != 0) else f"{val:.2f}"

                ax.text(tx, ty, txt_val, color=txt_color, ha="center", va="center", fontsize=7, weight=weight, zorder=3)

    plt.colorbar(m, ax=ax, fraction=0.046, pad=0.04)


def make_triangle_comparison_plot(
    q_true: np.ndarray,
    q_est: np.ndarray,
    out_path: Path,
    title_true: str = "Q_star",
    title_est: str = "Q_pi",
) -> Optional[Path]:
    """3-panel (Q_true, Q_est, diff) quad-triangle Q-table figure, matching the
    Gladius_Q_table_*.png visual style."""
    if not HAS_MATPLOTLIB:
        print("matplotlib is not installed; skipping triangle comparison plot.", file=sys.stderr)
        return None

    n_states, n_actions = q_true.shape
    side = int(np.sqrt(n_states))
    if side * side != n_states or n_actions != 4:
        raise ValueError(f"Expected square grid with 4 actions, got shape {q_true.shape}")

    q_true_grid = q_true.reshape(side, side, n_actions)
    q_est_grid = q_est.reshape(side, side, n_actions)
    diff_grid = q_true_grid - q_est_grid

    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    _plot_q_table_quad(axes[0], q_true_grid, title_true, cmap="plasma", is_qstar=True)
    _plot_q_table_quad(axes[1], q_est_grid, title_est, cmap="viridis")
    _plot_q_table_quad(axes[2], diff_grid, f"diff_Q ({title_true} - {title_est})", cmap="RdBu", is_diff=True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_setup_documentation(out_dir: Path, args: argparse.Namespace) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_path = out_dir / "setup.md"
    args_dict = to_python_types(vars(args))
    command_tokens = [sys.executable, *sys.argv]
    command = " ".join(shlex.quote(token) for token in command_tokens)
    script_path = Path(sys.argv[0]).resolve()
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

    content = "\n".join(
        [
            "# Setup",
            "",
            f"- Timestamp: `{timestamp}`",
            f"- Working directory: `{Path.cwd()}`",
            f"- Script: `{script_path}`",
            f"- Python version: `{platform.python_version()}`",
            "",
            "## Command",
            "",
            "```bash",
            command,
            "```",
            "",
            "## Arguments",
            "",
            "```json",
            json.dumps(args_dict, indent=2, sort_keys=True),
            "```",
            "",
        ]
    )
    setup_path.write_text(content, encoding="utf-8")
    return setup_path


def main() -> None:
    args = parse_args()
    validate_args(args)
    np.random.seed(args.seed)

    env = gym.make("FrozenLake-v1", map_name="8x8", is_slippery=True)

    try:
        n_states = env.observation_space.n
        n_actions = env.action_space.n
        probs, next_states, rewards, dones = build_transition_arrays(env)

        q_true_train, vi_iters_train, vi_delta_train = soft_value_iteration(
            probs=probs,
            next_states=next_states,
            rewards=rewards,
            dones=dones,
            gamma=args.gamma,
            temperature=args.train_temperature,
        )
        q_true_data, vi_iters_data, vi_delta_data = soft_value_iteration(
            probs=probs,
            next_states=next_states,
            rewards=rewards,
            dones=dones,
            gamma=args.gamma,
            temperature=args.dataset_policy_temperature,
        )

        n_expert = int(round(args.n_total_trajectories * args.expert_ratio))
        n_eps = args.n_total_trajectories - n_expert

        expert_data = collect_expert_trajectories(
            env=env,
            q_star=q_true_data,
            num_episodes=n_expert,
            gamma=args.gamma,
            seed=args.seed + 101,
            temperature=args.dataset_policy_temperature,
        )
        eps_data, behavior_stats = collect_epsilon_greedy_behavior_trajectories(
            env=env,
            q_star=q_true_data,
            num_episodes=n_eps,
            gamma=args.gamma,
            seed=args.seed + 202,
            epsilon=args.epsilon,
            temperature=args.dataset_policy_temperature,
            explore_non_greedy_only=args.explore_non_greedy_only,
        )
        dataset = expert_data + eps_data
        trans_s, trans_a, _trans_r, trans_s_next, trans_done = build_transition_dataset(dataset)

        q_init, xi_init, init_info = build_initial_tables(
            init_q_mode=args.init_q_mode,
            init_q_from=args.init_q_from,
            init_xi_mode=args.init_xi_mode,
            q_true_train=q_true_train,
            q_true_data=q_true_data,
            trans_s=trans_s,
            trans_a=trans_a,
            trans_s_next=trans_s_next,
            trans_done=trans_done,
            train_temperature=args.train_temperature,
            dataset_policy_temperature=args.dataset_policy_temperature,
            n_states=n_states,
            n_actions=n_actions,
        )

        q_est, xi_est, train_logs = train_off_gladius(
            trajectories=dataset,
            n_states=n_states,
            n_actions=n_actions,
            gamma=args.gamma,
            temperature=args.train_temperature,
            lr_q=args.lr_q,
            lr_xi=args.lr_xi,
            steps=args.train_steps,
            xi_steps_per_q=args.xi_steps_per_q,
            batch_trans=args.batch_trans,
            seed=args.seed + 303,
            q_objective_transform=args.q_objective_transform,
            grad_clip=args.grad_clip,
            param_clip=args.param_clip,
            q_init=q_init,
            xi_init=xi_init,
        )

        covered_data, success_data = evaluate_expert_coverage(
            env=env,
            q_star=q_true_data,
            episodes=args.coverage_eval_episodes,
            seed=args.seed + 404,
            temperature=args.dataset_policy_temperature,
        )
        covered_train, success_train = evaluate_expert_coverage(
            env=env,
            q_star=q_true_train,
            episodes=args.coverage_eval_episodes,
            seed=args.seed + 505,
            temperature=args.train_temperature,
        )
        eval_temperatures = unique_temperatures(
            [args.train_temperature] + list(args.policy_eval_temperatures)
        )
        horizon = int(getattr(getattr(env, "spec", None), "max_episode_steps", 100) or 100)
        init_state_dist = initial_state_distribution(env)

        policy_evaluation: Dict[str, Any] = {
            "episodes": int(args.policy_eval_episodes),
            "learned_q_est": {},
            "reference_q_true_train": evaluate_q_policy_rollouts(
                env=env,
                q_values=q_true_train,
                episodes=args.policy_eval_episodes,
                seed=args.seed + 606,
                gamma=args.gamma,
                policy_temperature=args.train_temperature,
            ),
            "reference_q_true_data": evaluate_q_policy_rollouts(
                env=env,
                q_values=q_true_data,
                episodes=args.policy_eval_episodes,
                seed=args.seed + 707,
                gamma=args.gamma,
                policy_temperature=args.dataset_policy_temperature,
            ),
        }
        q_l2_learned_policy: Dict[str, Any] = {
            "occupancy_source": "exact_discounted_state_action_occupancy",
            "learned_q_est": {},
        }
        q_l2_soft_optimal_policy = {
            "occupancy_source": "exact_discounted_state_action_occupancy",
            "occupancy_policy": "reference_q_true_train",
            "reference_policy_temperature": float(args.train_temperature),
            "vs_train_temp_reference": exact_q_l2_metrics_under_policy(
                probs=probs,
                next_states=next_states,
                dones=dones,
                q_eval=q_est,
                q_reference=q_true_train,
                q_policy=q_true_train,
                gamma=args.gamma,
                policy_temperature=args.train_temperature,
                horizon=horizon,
                initial_state_dist=init_state_dist,
            ),
            "vs_data_temp_reference": exact_q_l2_metrics_under_policy(
                probs=probs,
                next_states=next_states,
                dones=dones,
                q_eval=q_est,
                q_reference=q_true_data,
                q_policy=q_true_train,
                gamma=args.gamma,
                policy_temperature=args.train_temperature,
                horizon=horizon,
                initial_state_dist=init_state_dist,
            ),
        }

        for idx, temperature in enumerate(eval_temperatures):
            temp_key = format_temperature_key(temperature)
            policy_evaluation["learned_q_est"][temp_key] = evaluate_q_policy_rollouts(
                env=env,
                q_values=q_est,
                episodes=args.policy_eval_episodes,
                seed=args.seed + 808 + idx,
                gamma=args.gamma,
                policy_temperature=temperature,
            )
            q_l2_learned_policy["learned_q_est"][temp_key] = {
                "vs_train_temp_reference": exact_q_l2_metrics_under_policy(
                    probs=probs,
                    next_states=next_states,
                    dones=dones,
                    q_eval=q_est,
                    q_reference=q_true_train,
                    q_policy=q_est,
                    gamma=args.gamma,
                    policy_temperature=temperature,
                    horizon=horizon,
                    initial_state_dist=init_state_dist,
                ),
                "vs_data_temp_reference": exact_q_l2_metrics_under_policy(
                    probs=probs,
                    next_states=next_states,
                    dones=dones,
                    q_eval=q_est,
                    q_reference=q_true_data,
                    q_policy=q_est,
                    gamma=args.gamma,
                    policy_temperature=temperature,
                    horizon=horizon,
                    initial_state_dist=init_state_dist,
                ),
            }

        abs_diff_train = np.abs(q_est - q_true_train)
        overall_mae_train = float(abs_diff_train.mean())
        covered_mae_train = (
            float(abs_diff_train[covered_data].mean()) if covered_data.any() else float("nan")
        )
        uncovered_mae_train = (
            float(abs_diff_train[~covered_data].mean()) if (~covered_data).any() else float("nan")
        )
        argmax_agreement_train = float(
            np.mean(np.argmax(q_est, axis=1) == np.argmax(q_true_train, axis=1))
        )

        abs_diff_data = np.abs(q_est - q_true_data)
        overall_mae_data = float(abs_diff_data.mean())
        argmax_agreement_data = float(
            np.mean(np.argmax(q_est, axis=1) == np.argmax(q_true_data, axis=1))
        )

        all_returns = np.array([traj.discounted_return for traj in dataset], dtype=np.float64)
        expert_returns = np.array([traj.discounted_return for traj in expert_data], dtype=np.float64)
        eps_returns = np.array([traj.discounted_return for traj in eps_data], dtype=np.float64)

        out_dir = resolve_results_dir(args.output_dir)
        args.output_dir = str(out_dir)
        fig_all, fig_cov = make_qdiff_plots(
            q_true=q_true_train,
            q_est=q_est,
            covered_states=covered_data,
            out_dir=out_dir,
            map_desc=np.asarray(env.unwrapped.desc).astype(str),
        )
        setup_doc = write_setup_documentation(out_dir=out_dir, args=args)

        results = {
            "algorithm": "off_gladius",
            "implementation": "tabular_transition_sgda",
            "reward_source": "observed_step_rewards",
            "env": "FrozenLake-v1",
            "map_name": "8x8",
            "is_slippery": True,
            "seed": args.seed,
            "gamma": args.gamma,
            "train_temperature": args.train_temperature,
            "dataset_policy_temperature": args.dataset_policy_temperature,
            "dataset_mix": {
                "expert_temp_data_ratio": args.expert_ratio,
                "epsilon_greedy_temp_data_ratio": 1.0 - args.expert_ratio,
                "epsilon": args.epsilon,
                "explore_non_greedy_only": args.explore_non_greedy_only,
                "n_total_trajectories": args.n_total_trajectories,
                "n_expert": n_expert,
                "n_epsilon_greedy": n_eps,
                "epsilon_behavior_stats": behavior_stats,
            },
            "vi_train_temp_iterations": vi_iters_train,
            "vi_train_temp_delta": vi_delta_train,
            "vi_data_temp_iterations": vi_iters_data,
            "vi_data_temp_delta": vi_delta_data,
            "n_states": n_states,
            "n_actions": n_actions,
            "train_steps": args.train_steps,
            "xi_steps_per_q": args.xi_steps_per_q,
            "batch_trans": args.batch_trans,
            "lr_q": args.lr_q,
            "lr_xi": args.lr_xi,
            "warm_start_q": bool(init_info["has_q_init"]),
            "init_q_mode": init_info["requested_mode"],
            "init_q_mode_effective": init_info["effective_mode"],
            "init_q_from": init_info["from_path"],
            "init_q_soft_vi_reference": init_info["soft_vi_reference"],
            "init_q_soft_vi_temperature": init_info["soft_vi_temperature"],
            "init_xi_mode": args.init_xi_mode,
            "q_objective_transform": args.q_objective_transform,
            "grad_clip": args.grad_clip,
            "param_clip": args.param_clip,
            "dataset_return_stats": {
                "all_mean": float(all_returns.mean()),
                "all_std": float(all_returns.std()),
                "all_min": float(all_returns.min()),
                "all_max": float(all_returns.max()),
                "expert_mean": float(expert_returns.mean()) if expert_returns.size else 0.0,
                "eps_mean": float(eps_returns.mean()) if eps_returns.size else 0.0,
                "all_success_rate": float(success_rate_from_trajs(dataset)),
                "expert_success_rate": float(success_rate_from_trajs(expert_data)),
                "eps_success_rate": float(success_rate_from_trajs(eps_data)),
            },
            "coverage_data_temp": {
                "covered_states_count": int(covered_data.sum()),
                "success_rate": float(success_data),
            },
            "coverage_train_temp": {
                "covered_states_count": int(covered_train.sum()),
                "success_rate": float(success_train),
            },
            "q_similarity_vs_train_temp": {
                "overall_mae": overall_mae_train,
                "covered_mae_using_data_temp_mask": covered_mae_train,
                "uncovered_mae_using_data_temp_mask": uncovered_mae_train,
                "argmax_state_agreement": argmax_agreement_train,
                "q_true_min": float(q_true_train.min()),
                "q_true_max": float(q_true_train.max()),
                "q_true_mean": float(q_true_train.mean()),
                "q_est_min": float(q_est.min()),
                "q_est_max": float(q_est.max()),
                "q_est_mean": float(q_est.mean()),
            },
            "q_similarity_vs_data_temp_reference": {
                "overall_mae": overall_mae_data,
                "argmax_state_agreement": argmax_agreement_data,
            },
            "figure_all_states": str(fig_all) if fig_all is not None else None,
            "figure_covered_states": str(fig_cov) if fig_cov is not None else None,
            "setup_documentation": str(setup_doc),
            "plotting_enabled": bool(HAS_MATPLOTLIB),
            "policy_evaluation": policy_evaluation,
            "q_l2_learned_policy": q_l2_learned_policy,
            "q_l2_soft_optimal_policy": q_l2_soft_optimal_policy,
            "train_logs": train_logs,
        }

        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(to_python_types(results), handle, indent=2)

        np.save(out_dir / "q_true.npy", q_true_train)
        np.save(out_dir / "q_true_train_temp.npy", q_true_train)
        np.save(out_dir / "q_true_data_temp.npy", q_true_data)
        np.save(out_dir / "q_est.npy", q_est)
        np.save(out_dir / "xi_est.npy", xi_est)
        np.save(out_dir / "covered_states_mask.npy", covered_data)
        np.save(out_dir / "covered_states_mask_data_temp.npy", covered_data)
        np.save(out_dir / "covered_states_mask_train_temp.npy", covered_train)

        print(json.dumps(to_python_types(results), indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
