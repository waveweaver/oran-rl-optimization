import numpy as np
import pandas as pd
import pytest

from oranrl.agents import regret_curve, run_bandit
from oranrl.data import action_table, reward
from oranrl.env import N_ACTIONS, SlicingReplayEnv


def synthetic_windows(best: int = 17, n: int = 20, seed: int = 0) -> pd.DataFrame:
    """Every action measured n times on one base station; `best` has the most eMBB."""
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(N_ACTIONS):
        for _ in range(n):
            rows.append({"bs": 1, "action": a,
                         "embb_mbps": (8.0 if a == best else 2.0) + rng.normal(0, 0.3),
                         "mtc_mbps": 0.1, "urllc_mbps": 0.2, "urllc_delay_ms": 5.0})
    return pd.DataFrame(rows)


def test_action_table_covers_84_unique_actions():
    t = action_table()
    assert len(t) == N_ACTIONS
    assert t.action.tolist() == list(range(N_ACTIONS))
    assert set(t.policy) == {"RR", "WF", "PF"}


def test_reward_penalises_delay():
    df = pd.DataFrame({"embb_mbps": [5, 5], "mtc_mbps": [0.1, 0.1], "urllc_mbps": [0.2, 0.2],
                       "urllc_delay_ms": [1.0, 100.0]})
    r = reward(df)
    assert r[0] > r[1]


def test_env_replays_only_measured_outcomes():
    w = synthetic_windows()
    env = SlicingReplayEnv(w, bs=1, episode_len=3, seed=0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    o, r, term, trunc, info = env.step(17)
    assert not term
    assert o[4 + 17] == 1.0  # previous action is one-hot encoded
    assert info["expected_reward"] == pytest.approx(env.mean_reward[17])
    measured = reward(w[w.action == 17])
    assert np.isclose(measured, r, atol=1e-5).any()
    env.step(0)
    assert env.step(0)[3]  # truncated after episode_len steps


def test_env_rejects_unmeasured_actions():
    w = synthetic_windows()
    with pytest.raises(ValueError):
        SlicingReplayEnv(w[w.action != 5], bs=1)


@pytest.mark.parametrize("kind", ["UCB1", "Thompson (Gaussian)", "epsilon-greedy (0.1)"])
def test_bandits_find_the_best_action(kind):
    env = SlicingReplayEnv(synthetic_windows(best=17), bs=1, episode_len=10_000)
    chosen = run_bandit(env, kind, 1500, seed=0)
    assert np.bincount(chosen[-300:], minlength=N_ACTIONS).argmax() == 17


def test_regret_curve():
    mr = np.array([0.0, 1.0, 0.5])
    np.testing.assert_allclose(regret_curve(np.array([1, 0, 2]), mr), [0.0, 1.0, 1.5])


def test_windows_summary():
    import pandas as pd

    from oranrl.experiment import windows_summary

    win = pd.DataFrame({"action": [0, 0, 1], "embb_mbps": [1.0, 2.0, 3.0],
                        "mtc_mbps": [0.1, 0.2, 0.3], "urllc_mbps": [0.2, 0.2, 0.4],
                        "urllc_delay_ms": [0.0, 0.0, 5.0]})
    s = windows_summary(win)
    assert s["windows"] == 3 and s["min_windows_per_action"] == 1
    assert s["median_mtc_mbps"] == 0.2 and s["share_windows_urllc_delay_zero"] == 0.667
