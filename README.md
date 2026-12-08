# oran-rl-optimization

RAN slicing control learned from measured network data, in two parts:

1. **Reproduction.** The deep RL agents released with the Colosseum COMMAG dataset (Bonati
   et al., IEEE Communications Magazine 2021) run exactly as released, and again with two bugs
   in the released test script fixed.
2. **Extension.** A replay environment built from the ColO-RAN dataset (Polese et al., IEEE
   TMC 2022). It compares PPO and DQN with simple bandit algorithms at choosing a slicing
   configuration.

All data is **emulated**. Both datasets were collected on the Colosseum network emulator with
srsRAN base stations and users, not on a live network. Nothing here controls a real network.
The experiments replay recorded measurements offline.

## 1. Reproducing the released COMMAG agents

The COMMAG repository ships three trained PPO policies (one per slice: eMBB, MTC, URLLC), the
encoder of the autoencoder that compresses their input, and `test_agent_release.py`. The
script samples KPI reports from the dataset, feeds them to the agents and prints the
scheduling policy each agent picks (0 = round robin, 1 = waterfilling, 2 = proportional fair).

The released script has two problems that change what the agents see:

| | Released script | Effect |
|---|---|---|
| 1 | `dl_buffer` is divided by 100,000 when the CSV is loaded, and again inside the loop | buffer occupancy reaches the agents 10⁵ times too small |
| 2 | `metric_dict` reads `ratio_granted_req` from column 3 and `slice_prb` from column 4, but the sampled columns are `[slice_id, dl_buffer, tx_brate, sum_requested_prbs, sum_granted_prbs]` | the agents get the *requested PRB count* as the grant ratio (a value in [0, 1]) and the *granted PRB count* as the slice size |

[`repro/run_released_agents.py`](repro/run_released_agents.py) imports the authors' own
functions, loads their saved models, and feeds both versions the **same** sampled reports
(300 iterations of 1,000 reports from `rome_static_close/tr10`, as in the released script).

| Slice | Actions, as released | Actions, corrected | Same action |
|---|---|---|---:|
| eMBB | WF 300 | WF 300 | 100% |
| MTC | WF 293, PF 7 | WF 300 | 97.7% |
| URLLC | WF 154, PF 146 | WF 300 | 51.3% |

The agents' inputs show why (`reports/results/released_agents_summary.json`). With the
released indexing, the agents' input values are in
the hundreds (mean encoder output for eMBB: 289, 386, 1067; PRB input 516). With the
corrected input they are of order 1 (0.21, 1.10, 0.47; PRB input 6). The released URLLC
agent therefore switches policy on noise in an input that is out of range. With the
corrected input, all three agents pick waterfilling for every sample.

The same holds for four other traffic configurations (100 iterations each,
`reports/results/released_agents_tr*.csv`; the initial RBGs are from the table in the COMMAG
repository's README):

| Configuration (initial RBGs eMBB/MTC/URLLC) | URLLC agent, as released | URLLC agent, corrected | MTC agent, same action |
|---|---|---|---:|
| tr0 (1/2/4) | WF 54, PF 46 | WF 100 | 99% |
| tr5 (4/1/2) | WF 68, PF 32 | WF 100 | 98% |
| tr13 (1/4/2) | WF 53, PF 47 | WF 100 | 100% |
| tr17 (1/2/4) | WF 55, PF 45 | WF 100 | 100% |

In every configuration the corrected agents choose waterfilling for all three slices, and the
eMBB agent's choice never changes. On this offline data the released policies are
effectively constant. The variation in the released URLLC agent's choices comes from the
input bugs, not from the traffic.

What this does and does not show:

* The agents load and run with the authors' environment (Python 3.8, TensorFlow 2.3,
  TF-Agents 0.6), and the two input bugs change their decisions.
* "Corrected" assumes the agents were trained on the documented features
  (`dl_buffer / 1e5`, `tx_brate`, `ratio_granted_req`, `slice_prb`). The training code was
  not released, so this cannot be confirmed.
* The closed-loop results in the paper cannot be reproduced offline. They need the live
  Colosseum setup, where an action changes the next reports.

## 2. RL vs bandits on replayed ColO-RAN measurements

### Environment

ColO-RAN ran 28 RBG allocations × 3 scheduling policies (RR, WF, PF) on 7 base stations. Each
of the 84 (allocation, policy) pairs is an *action*. The processed reports from
[oran-kpi-analytics](https://github.com/waveweaver/oran-kpi-analytics) are cut into 30 s
windows per base station: 43,161 windows, at least 356 per action
(`reports/results/windows_summary.json`).

At each step the controller picks an action. The environment returns a window drawn at random
from those **measured with that action** on that base station, together with its reward:

```
reward = log(1 + eMBB Mbps) + log(1 + 10 · MTC Mbps) + log(1 + 10 · URLLC Mbps) - 0.02 · URLLC queueing delay (ms)
```

The URLLC delay is a Little's-law estimate from buffer and rate, not a measured latency.

The next window depends only on the action, not on the past, because the dataset contains
no state dynamics. This is a contextual bandit presented as an MDP. That is all an offline
slicing dataset supports, and the experiment shows what this means for RL agents.

### Results

7 base stations × 5 seeds × 5,000 decisions (30 s each). The table is
`reports/results/agents_summary.csv`, which aggregates the 35 runs per agent in
`reports/results/agents.csv`. Regret is *expected* regret: the gap
between the best action's mean reward (known from all the data) and the mean reward of the
chosen action, summed over steps.

| Agent | Cumulative regret (mean ± sd) | Near-optimal share, last 1,000 steps | Settles on the best action |
|---|---:|---:|---:|
| **Thompson sampling (Gaussian)** | **241 ± 41** | **92.2%** | **74%** of runs |
| ε-greedy (ε = 0.1) | 484 ± 125 | 85.1% | 51% |
| UCB1 | 576 ± 63 | 74.3% | 51% |
| PPO (SB3) | 1,251 ± 233 | 68.6% | 49% |
| DQN (SB3) | 3,609 ± 1,027 | 13.5% | 3% |
| Fixed middle configuration (2/9/6 RBGs, PF) | 6,863 | – | – |

"Near-optimal" means within 0.05 of the best mean reward. PPO and DQN are trained online with
`gamma = 0`, which is correct for this environment. They still need far more samples than a
bandit, because they learn a value or policy network over an 88-dimensional observation that
carries no information about the next reward.

![Cumulative regret](reports/figures/regret.png)

**The best configuration.** Under the default objective, every base station's best action
gives eMBB 10 to 14 of the 17 RBGs (`reports/results/best_by_objective.csv`). Maximising
eMBB throughput alone gives almost the same choice. The reason is in the data: MTC and URLLC
traffic in ColO-RAN is light (median 0.12 and 0.24 Mbps per base station over all 30 s
windows) and is served by any allocation, and the estimated URLLC delay is zero in 98% of
windows (`reports/results/windows_summary.json`). So the
reward is dominated by eMBB, and with these traffic profiles slicing has little to trade off.

## Where the numbers come from

Part 1 runs in the authors' TF 2.3 environment (see [Reproduce](#reproduce)); `python` below is
that environment's interpreter, and `../colosseum-oran-commag-dataset` is the COMMAG repository
at commit 7331cd7. Part 2 needs the processed ColO-RAN reports from oran-kpi-analytics.

| README section | Command | Output file |
|---|---|---|
| 1. Released vs corrected actions, `tr10` (table) | `python repro/run_released_agents.py --upstream ../colosseum-oran-commag-dataset --tr tr10 --iterations 300 --out reports/results/released_agents.csv --summary reports/results/released_agents_summary.json` | `reports/results/released_agents.csv` (counts and same-action share per slice) |
| 1. Agent inputs (encoder outputs and PRB input) | same command | `reports/results/released_agents_summary.json` (`agent_input_mean`) |
| 1. Four other configurations | `python repro/run_released_agents.py --upstream ../colosseum-oran-commag-dataset --tr trN --iterations 100 --out reports/results/released_agents_trN.csv`, for N = 0, 5, 13, 17 | `reports/results/released_agents_tr0.csv`, `_tr5.csv`, `_tr13.csv`, `_tr17.csv` |
| 2. Environment: windows, minimum windows per action | `python -m oranrl.experiment` | `reports/results/windows_summary.json`, `reports/results/run_metadata.json` |
| 2. Results table, including the fixed configuration | `python -m oranrl.experiment` | `reports/results/agents_summary.csv` (aggregated from `reports/results/agents.csv`) |
| 2. The best configuration | `python -m oranrl.experiment` | `reports/results/best_by_objective.csv` (RBG split per base station), `reports/results/windows_summary.json` (median MTC / URLLC rate, share of windows with zero URLLC delay) |

Counts and shares in the part 1 tables are tallies of the `action_released` and
`action_corrected` columns (0 = RR, 1 = WF, 2 = PF). The dataset layout (28 allocations, 3
policies, 7 base stations, 84 actions, 17 RBGs), the reward weights, the 88-dimensional
observation (4 window features + one-hot of the 84 actions) and the run lengths are inputs set
in the code and command lines, not results.

## Reproduce

```bash
pip install -e ".[dev]"
# ColO-RAN processed reports from oran-kpi-analytics must be in ../oran-kpi-analytics/data/processed
python -m oranrl.experiment          # part 2: every reports/results/ file except released_agents*, and the figure
pytest -q

# Part 1 needs the authors' environment and the COMMAG repository (commit 7331cd7)
uv venv --python 3.8 .venv-tf23
uv pip install --python .venv-tf23 tensorflow==2.3.0 tf-agents==0.6.0 tensorflow-probability==0.11.1 "numpy<1.19" "pandas<1.2" gym==0.17.3 "protobuf<3.21"
.venv-tf23/bin/python repro/run_released_agents.py --upstream ../colosseum-oran-commag-dataset \
  --summary reports/results/released_agents_summary.json
```

On Windows, the interpreter is `.venv-tf23\Scripts\python` instead of `.venv-tf23/bin/python`.

## Layout

```
src/oranrl/data.py        30 s action windows from the processed ColO-RAN reports; reward
src/oranrl/env.py         Gymnasium replay environment (84 actions)
src/oranrl/agents.py      epsilon-greedy, UCB1, Thompson sampling, PPO / DQN wrappers, regret
src/oranrl/experiment.py  the RL vs bandit experiment
repro/                    running the released COMMAG agents as released and corrected
tests/                    environment, reward, bandits, regret
```

## Authorship

Designed, built and maintained by Harsha Guntaka ([@waveweaver](https://github.com/waveweaver)).
Upstream code, datasets and models are credited in [ATTRIBUTION.md](ATTRIBUTION.md); see also
[CONTRIBUTORS.md](CONTRIBUTORS.md).

## License

Code: MIT ([LICENSE](LICENSE)). The COMMAG and ColO-RAN datasets and the released agents are
GPL-3.0 and are not redistributed here ([ATTRIBUTION.md](ATTRIBUTION.md)).
