"""
Gymnasium-shaped wrapper around minatar.Environment so the offline training
scripts can evaluate with the same reset/step loop they use for the control
tasks. Observations are returned as (C, 10, 10) float32 in {0, 1}.
"""
from __future__ import annotations

import numpy as np
from minatar import Environment


class _Space:
    def __init__(self, shape=None, n=None):
        self.shape = shape
        self.n = n


class MinAtarGym:
    def __init__(self, game: str, max_steps: int = 10_000,
                 sticky_action_prob: float = 0.1, difficulty_ramping: bool = True):
        self.env = Environment(game, sticky_action_prob=sticky_action_prob,
                               difficulty_ramping=difficulty_ramping)
        self.max_steps = max_steps
        self.t = 0
        c = self.env.state().shape[2]
        self.observation_space = _Space(shape=(c, 10, 10))
        self.action_space = _Space(n=self.env.num_actions())

    def _obs(self) -> np.ndarray:
        return self.env.state().transpose(2, 0, 1).astype(np.float32)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.env.seed(seed)
        self.env.reset()
        self.t = 0
        return self._obs(), {}

    def step(self, action: int):
        r, done = self.env.act(int(action))
        self.t += 1
        truncated = (not done) and self.t >= self.max_steps
        return self._obs(), float(r), bool(done), truncated, {}

    def close(self) -> None:
        pass


def make_minatar(game: str, **kw) -> MinAtarGym:
    return MinAtarGym(game, **kw)
