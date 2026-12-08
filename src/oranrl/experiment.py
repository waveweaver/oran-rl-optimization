"""``python -m oranrl.experiment`` - RL vs bandits on the replay environment.

For each of the 7 base stations and 5 seeds, every agent controls the slicing configuration
for 5,000 steps (5,000 x 30 s of replayed measurements). Reported: cumulative expected
regret, share of steps on a near-optimal action (within 0.05 of the best mean reward), and
the action each agent settles on. A second objective (maximise eMBB throughput only) shows how
the reward choice changes the chosen allocation.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .agents import regret_curve, run_bandit, run_sb3  # noqa: E402
from .data import action_table, build  # noqa: E402
from .env import SlicingReplayEnv  # noqa: E402

AGENTS = ["epsilon-greedy (0.1)", "UCB1", "Thompson (Gaussian)", "PPO", "DQN"]
STEPS, SEEDS = 5000, [0, 1, 2, 3, 4]


def embb_only(df):
    return df.embb_mbps.to_numpy()


def windows_summary(win: pd.DataFrame) -> dict:
    """The traffic facts the README quotes, over all 30 s windows of all base stations."""
    return {"windows": int(len(win)),
            "min_windows_per_action": int(win.groupby("action").size().min()),
            "median_embb_mbps": round(float(win.embb_mbps.median()), 3),
            "median_mtc_mbps": round(float(win.mtc_mbps.median()), 3),
            "median_urllc_mbps": round(float(win.urllc_mbps.median()), 3),
            "share_windows_urllc_delay_zero": round(float((win.urllc_delay_ms == 0).mean()), 3)}


def agents_summary(res: pd.DataFrame, steps: int = STEPS) -> pd.DataFrame:
    """The README's agent table from agents.csv: mean and sample sd of cumulative regret over
    the base station x seed runs, mean near-optimal share, share of runs whose most frequent
    action in the last 1,000 steps is the best action, and the fixed middle configuration's
    regret over the same number of steps (mean over base stations)."""
    g = res.groupby("agent", sort=False)
    out = pd.DataFrame({
        "runs": g.size(),
        "cum_regret_mean": g.cum_regret.mean(),
        "cum_regret_sd": g.cum_regret.std(ddof=1),
        "near_optimal_share_last_1000": g.near_optimal_share_last_1000.mean(),
        "share_runs_settled_on_best": (res.settled_action == res.best_action).groupby(
            res.agent, sort=False).mean()}).reset_index()
    fixed = res.groupby("bs").default_regret_per_step.first().mean() * steps
    fixed_row = {"agent": "fixed middle configuration (tr13, PF)", "runs": res.bs.nunique(),
                 "cum_regret_mean": fixed}
    return pd.concat([out, pd.DataFrame([fixed_row])], ignore_index=True).round(3)


def write_windows_summary(win: pd.DataFrame, path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(windows_summary(win), indent=2) + "\n")


def main() -> None:
    out = Path("reports")
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    win = build(Path("../oran-kpi-analytics/data/processed"), Path("data/windows.parquet"))
    write_windows_summary(win, out / "results" / "windows_summary.json")
    acts = action_table().set_index("action")
    rows, curves = [], {a: [] for a in AGENTS}
    for bs in sorted(win.bs.unique()):
        env = SlicingReplayEnv(win, bs=int(bs), episode_len=STEPS)
        mr = env.mean_reward
        near = mr >= mr.max() - 0.05
        default = 13 * 3 + 2  # tr13 (2/9/6 RBGs), PF: a middle-of-the-range configuration
        for seed in SEEDS:
            for agent in AGENTS:
                env.reset(seed=seed)
                chosen = (run_sb3(env, agent, STEPS, seed) if agent in ("PPO", "DQN")
                          else run_bandit(env, agent, STEPS, seed))
                reg = regret_curve(chosen, mr)
                curves[agent].append(reg)
                last = chosen[-1000:]
                settled = int(np.bincount(last, minlength=84).argmax())
                rows.append({"bs": int(bs), "seed": seed, "agent": agent,
                             "cum_regret": float(reg[-1]),
                             "near_optimal_share_last_1000": float(near[last].mean()),
                             "settled_action": settled,
                             "settled_regret": float(mr.max() - mr[settled]),
                             "best_action": int(mr.argmax()),
                             "default_regret_per_step": float(mr.max() - mr[default])})
            print(f"bs {bs} seed {seed} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "results" / "agents.csv", index=False)
    agents_summary(res).to_csv(out / "results" / "agents_summary.csv", index=False,
                               lineterminator="\n")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for agent, cs in curves.items():
        c = np.array(cs)
        m = c.mean(0)
        ax.plot(m, label=agent)
        ax.fill_between(np.arange(len(m)), np.quantile(c, 0.1, 0), np.quantile(c, 0.9, 0),
                        alpha=0.15)
    ax.set_xlabel("decision steps (30 s each)")
    ax.set_ylabel("cumulative expected regret")
    ax.set_title("Replayed ColO-RAN outcomes, 7 base stations x 5 seeds")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "figures" / "regret.png", dpi=150)
    plt.close(fig)

    # Reward choice: which configuration is best under each objective (full data, per BS)
    best = []
    for name, fn in (("PF utility - URLLC delay (default)", None), ("eMBB throughput only",
                                                                   embb_only)):
        for bs in sorted(win.bs.unique()):
            env = SlicingReplayEnv(win, bs=int(bs), **({} if fn is None else {"reward_fn": fn}))
            a = int(env.mean_reward.argmax())
            row = acts.loc[a]
            sub = win[(win.bs == bs) & (win.action == a)]
            best.append({"objective": name, "bs": int(bs), "action": a, "policy": row.policy,
                         "rbg_embb/mtc/urllc": f"{row.rbg_embb}/{row.rbg_mtc}/{row.rbg_urllc}",
                         "embb_mbps": sub.embb_mbps.mean(), "mtc_mbps": sub.mtc_mbps.mean(),
                         "urllc_mbps": sub.urllc_mbps.mean()})
    pd.DataFrame(best).to_csv(out / "results" / "best_by_objective.csv", index=False)
    (out / "results" / "run_metadata.json").write_text(json.dumps(
        {"steps": STEPS, "seeds": SEEDS, "base_stations": int(win.bs.nunique()),
         "windows": int(len(win))}, indent=2))
    print(res.groupby("agent")[["cum_regret", "near_optimal_share_last_1000",
                                "settled_regret"]].mean().round(3))


if __name__ == "__main__":
    main()
