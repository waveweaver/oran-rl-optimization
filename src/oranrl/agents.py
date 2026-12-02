"""Learning agents compared on the replay environment. All are scored by *expected* regret:
the gap between the best action's true mean reward (known from the full dataset) and the
mean reward of the action each agent chose, summed over steps."""

from __future__ import annotations

import numpy as np

from .env import N_ACTIONS, SlicingReplayEnv


def run_bandit(env: SlicingReplayEnv, kind: str, steps: int, seed: int) -> np.ndarray:
    """Returns the action chosen at each step."""
    rng = np.random.default_rng(seed)
    n = np.zeros(N_ACTIONS)
    mean = np.zeros(N_ACTIONS)
    m2 = np.zeros(N_ACTIONS)  # for Gaussian Thompson sampling
    env.reset(seed=seed)
    chosen = np.empty(steps, dtype=int)
    for t in range(steps):
        if t < N_ACTIONS:  # play every arm once
            a = t
        elif kind == "epsilon-greedy (0.1)":
            a = rng.integers(N_ACTIONS) if rng.random() < 0.1 else int(np.argmax(mean))
        elif kind == "UCB1":
            a = int(np.argmax(mean + 0.5 * np.sqrt(2 * np.log(t + 1) / n)))
        elif kind == "Thompson (Gaussian)":
            var = np.where(n > 1, m2 / np.maximum(n - 1, 1), 0.25) / n
            a = int(np.argmax(rng.normal(mean, np.sqrt(var))))
        else:
            raise ValueError(kind)
        _, r, _, trunc, _ = env.step(a)
        if trunc:
            env.reset()
        n[a] += 1
        d = r - mean[a]
        mean[a] += d / n[a]
        m2[a] += d * (r - mean[a])
        chosen[t] = a
    return chosen


def run_sb3(env: SlicingReplayEnv, kind: str, steps: int, seed: int) -> np.ndarray:
    """Train PPO or DQN (Stable-Baselines3) online for `steps` environment steps and record
    the action taken at every step of training."""
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.callbacks import BaseCallback

    class Record(BaseCallback):
        def __init__(self):
            super().__init__()
            self.actions: list[int] = []

        def _on_step(self) -> bool:
            self.actions.extend(int(a) for a in np.atleast_1d(self.locals["actions"]))
            return True

    rec = Record()
    if kind == "PPO":
        model = PPO("MlpPolicy", env, n_steps=256, batch_size=64, gamma=0.0, seed=seed,
                    verbose=0, device="cpu")
    elif kind == "DQN":
        model = DQN("MlpPolicy", env, learning_starts=N_ACTIONS, buffer_size=steps,
                    exploration_fraction=0.3, gamma=0.0, seed=seed, verbose=0, device="cpu")
    else:
        raise ValueError(kind)
    model.learn(total_timesteps=steps, callback=rec)
    return np.array(rec.actions[:steps])


def regret_curve(chosen: np.ndarray, mean_reward: np.ndarray) -> np.ndarray:
    return np.cumsum(mean_reward.max() - mean_reward[chosen])
