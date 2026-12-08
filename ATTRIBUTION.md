# Attribution

## What this repository uses from upstream

| Upstream | Pinned commit | License | Used for |
|---|---|---|---|
| [wineslab/colosseum-oran-commag-dataset](https://github.com/wineslab/colosseum-oran-commag-dataset) | `7331cd725fe42b5b9930fdc8acee3006cea00bd7` | GPL-3.0 | Part 1: the trained PPO agents and encoder (`ml_models/`), the KPI reports, and the helper functions of `test_agent_release.py`, which `repro/run_released_agents.py` imports at run time |
| [wineslab/colosseum-oran-coloran-dataset](https://github.com/wineslab/colosseum-oran-coloran-dataset) | `bd86629d07d5fbfb778ebe3afd9d0b05e5191c6b` | GPL-3.0 | Part 2: the measured KPI reports behind the replay environment (processed by oran-kpi-analytics) |

None of the upstream code, models or data is copied into this repository. The trained agents,
their training, the network setup on the Colosseum emulator and all measurements belong to
the authors:

* L. Bonati, S. D'Oro, M. Polese, S. Basagni, T. Melodia, "Intelligence and Learning in O-RAN
  for Data-driven NextG Cellular Networks," *IEEE Communications Magazine*, vol. 59, no. 10,
  pp. 21-27, October 2021.
* M. Polese, L. Bonati, S. D'Oro, S. Basagni, T. Melodia, "ColO-RAN: Developing Machine
  Learning-based xApps for Open RAN Closed-loop Control on Programmable Experimental
  Platforms," *IEEE Transactions on Mobile Computing*, 2022.

Stable-Baselines3 (MIT) provides the PPO and DQN implementations.

## Software

No third-party code is copied. Libraries used (installed separately, not committed):

| Library | Version | License | Used for |
|---|---|---|---|
| Python | 3.8.20 | PSF-2.0 | Part 1 environment |
| [TensorFlow](https://github.com/tensorflow/tensorflow) | 2.3.0 | Apache-2.0 | Part 1: loading and running the released agents and encoder |
| [TF-Agents](https://github.com/tensorflow/agents) | 0.6.0 | Apache-2.0 | Part 1 |
| [TensorFlow Probability](https://github.com/tensorflow/probability) | 0.11.1 | Apache-2.0 | Part 1 |
| [Gym](https://github.com/openai/gym) | 0.17.3 | MIT | Part 1 (imported by the upstream script) |
| [NumPy](https://github.com/numpy/numpy), [pandas](https://github.com/pandas-dev/pandas) | 1.18.5, 1.1.5 (part 1); part 2 not recorded (>= 1.26, >= 2.2) | BSD-3-Clause | both parts |
| [orankpi](https://github.com/waveweaver/oran-kpi-analytics) | v0.1.0 (pinned in `pyproject.toml`) | MIT | Part 2: processed ColO-RAN reports and the RBG configuration table |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) | not recorded (>= 2.3) | MIT | Part 2: PPO and DQN |
| [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) | not recorded (>= 0.29) | MIT | Part 2: replay environment API |
| [PyTorch](https://github.com/pytorch/pytorch) | not recorded (>= 2.2) | BSD-3-Clause | Part 2: Stable-Baselines3 backend |
| [DuckDB](https://github.com/duckdb/duckdb) | not recorded (>= 1.0) | MIT | Part 2: building the 30 s windows |
| [PyArrow](https://github.com/apache/arrow) | not recorded (>= 15) | Apache-2.0 | Part 2: Parquet cache |
| [Matplotlib](https://github.com/matplotlib/matplotlib) | not recorded (>= 3.8) | Matplotlib licence (BSD-style) | Part 2: figure |

Part 1 versions are pinned by the README's `uv pip install` line; Python 3.8.20, NumPy 1.18.5
and pandas 1.1.5 are what that line resolved to in the environment used for part 1.

## What is new in this repository

* The side-by-side run of the released agents with and without the two input bugs in
  `test_agent_release.py`, and the analysis of the encoder inputs.
* The 30 s action windows, the reward, and the Gymnasium replay environment.
* The bandit implementations, the regret-based comparison with PPO and DQN, and the analysis
  of which configuration is best under each objective.
