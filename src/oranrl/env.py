"""A controlled slicing environment that replays measured outcomes.

Each step the controller picks one of 84 actions (RBG allocation x scheduling policy); the
environment returns a 30 s window drawn at random from the windows *measured* with that action
on the same base station, and the reward of that window. The observation is the last window's
slice KPIs plus the previous action.

What this environment is and is not:
* the outcomes are real measurements from the Colosseum emulator, so the reward of each
  action has realistic mean and variance;
* there are no state dynamics: the next window depends only on the action taken, not on the
  past. This is a contextual bandit dressed as an MDP, which is exactly what offline slicing
  datasets support - the experiment shows what that means for RL versus bandit algorithms;
* it is offline replay, not closed-loop control of a network.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from .data import reward

N_ACTIONS = 84
OBS_COLS = ["embb_mbps", "mtc_mbps", "urllc_mbps", "urllc_delay_ms"]


class SlicingReplayEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, windows: pd.DataFrame, bs: int | None = None, episode_len: int = 200,
                 reward_fn=reward, seed: int | None = None):
        super().__init__()
        d = windows if bs is None else windows[windows.bs == bs]
        r = reward_fn(d)
        self.pools = {a: (d.loc[d.action == a, OBS_COLS].to_numpy(np.float32),
                          r[(d.action == a).to_numpy()].astype(np.float32))
                      for a in range(N_ACTIONS)}
        missing = [a for a, (x, _) in self.pools.items() if len(x) == 0]
        if missing:
            raise ValueError(f"no measured windows for actions {missing}")
        self.mean_reward = np.array([self.pools[a][1].mean() for a in range(N_ACTIONS)])
        self.episode_len = episode_len
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(-np.inf, np.inf, (len(OBS_COLS) + N_ACTIONS,),
                                            np.float32)
        self._rng = np.random.default_rng(seed)
        self._t = 0
        self._obs = np.zeros(self.observation_space.shape, np.float32)

    def _encode(self, kpis: np.ndarray, action: int) -> np.ndarray:
        o = np.zeros(self.observation_space.shape, np.float32)
        o[:4] = [kpis[0] / 10, kpis[1] * 5, kpis[2] * 3, np.log1p(kpis[3])]
        o[4 + action] = 1.0
        return o

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._t = 0
        self._obs = np.zeros(self.observation_space.shape, np.float32)
        return self._obs, {}

    def step(self, action):
        a = int(action)
        x, r = self.pools[a]
        i = self._rng.integers(len(r))
        self._t += 1
        self._obs = self._encode(x[i], a)
        return self._obs, float(r[i]), False, self._t >= self.episode_len, {
            "expected_reward": float(self.mean_reward[a])}
