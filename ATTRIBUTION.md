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

## What is new in this repository

* The side-by-side run of the released agents with and without the two input bugs in
  `test_agent_release.py`, and the analysis of the encoder inputs.
* The 30 s action windows, the reward, and the Gymnasium replay environment.
* The bandit implementations, the regret-based comparison with PPO and DQN, and the analysis
  of which configuration is best under each objective.
