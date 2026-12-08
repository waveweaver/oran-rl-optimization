"""Run the DRL agents released with the COMMAG dataset (Bonati et al., IEEE Commun. Mag. 2021).

Requires the authors' environment: Python 3.8, TensorFlow 2.3, TF-Agents 0.6 (see
repro/README.md). Uses the upstream repository at the pinned commit 7331cd7 and imports the
authors' own helper functions from test_agent_release.py.

The released test script contains two problems, found while reproducing it:
  1. dl_buffer is divided by 100,000 when the CSV is loaded (scale_dl_buffer=True) and again
     inside the loop (`row[0] /= 100000`), so the agents see it 1e5 times too small.
  2. metric_dict points "ratio_granted_req" at column 3 and "slice_prb" at column 4, but the
     sampled columns are [slice_id, dl_buffer, tx_brate, sum_requested_prbs,
     sum_granted_prbs]: the agents receive sum_requested_prbs as the
     grant ratio and sum_granted_prbs as the slice PRB count (slice_prb is not extracted).

This script feeds both versions the same sampled reports and records the actions, so the
effect of the two problems can be measured. It does not retrain anything: the agents'
training code and training data pipeline are not released.

Usage (from the repository root, in the TF 2.3 environment):
  python repro/run_released_agents.py --upstream <path to colosseum-oran-commag-dataset>
      [--tr tr10] [--iterations 300] [--out reports/results/released_agents.csv]
      [--summary reports/results/released_agents_summary.json]

--out gets one row per iteration and slice with both actions. --summary (optional) gets, per
slice and version, the mean agent input (the three encoder outputs and the PRB input) and the
action counts, which are otherwise only printed.
"""

import argparse
import importlib.util
import json
import os

import numpy as np
import pandas as pd

SLICES = {0: "embb", 1: "mtc", 2: "urllc"}


def load_upstream(path):
    spec = importlib.util.spec_from_file_location("commag_release",
                                                  os.path.join(path, "test_agent_release.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", required=True)
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--tr", default="tr10", help="slice_traffic/rome_static_close/<tr> to sample")
    p.add_argument("--out", default="reports/results/released_agents.csv")
    p.add_argument("--summary", default=None,
                   help="optional JSON file for mean agent inputs and action counts")
    a = p.parse_args()
    import tensorflow as tf

    up = load_upstream(a.upstream)
    cols = ["Timestamp", "num_ues", "IMSI", "RNTI", "empty_1", "slicing_enabled", "slice_id",
            "slice_prb", "power_multiplier", "scheduling_policy", "empty_2", "dl_mcs",
            "dl_n_samples", "dl_buffer [bytes]", "tx_brate downlink [Mbps]",
            "tx_pkts downlink", "tx_errors downlink (%)", "dl_cqi", "empty_3", "ul_mcs",
            "ul_n_samples", "ul_buffer [bytes]", "rx_brate uplink [Mbps]", "rx_pkts uplink",
            "rx_errors uplink (%)", "ul_rssi", "ul_sinr", "phr", "empty_4",
            "sum_requested_prbs", "sum_granted_prbs", "empty_5", "dl_pmi", "dl_ri", "ul_n",
            "ul_turbo_iters"]
    # One dataset with every column either version needs, loaded the authors' way
    # (dl_buffer divided by 1e5 once, ratio_granted_req added, zero-request rows dropped).
    data = up.entire_dataset_from_folder(
        main_folder=os.path.join(a.upstream, "slice_traffic", "rome_static_close", a.tr),
        wildcard="/*/*/slices_bs*/*_metrics.csv", col_names=cols,
        selected_col_names=["slice_id", "slice_prb", "dl_buffer [bytes]",
                            "tx_brate downlink [Mbps]", "sum_requested_prbs",
                            "sum_granted_prbs"])
    # The released script samples exactly these five columns (no ratio_granted_req column)
    released_cols = ["slice_id", "dl_buffer [bytes]", "tx_brate downlink [Mbps]",
                     "sum_requested_prbs", "sum_granted_prbs"]
    corrected_cols = ["slice_id", "dl_buffer [bytes]", "tx_brate downlink [Mbps]",
                      "ratio_granted_req", "slice_prb"]
    released_dict = {"dl_buffer [bytes]": 1, "tx_brate downlink [Mbps]": 2,
                     "ratio_granted_req": 3, "slice_id": 0, "slice_prb": 4}
    corrected_dict = {"slice_id": 0, "dl_buffer [bytes]": 1, "tx_brate downlink [Mbps]": 2,
                      "ratio_granted_req": 3, "slice_prb": 4}
    metrics = ["dl_buffer [bytes]", "tx_brate downlink [Mbps]", "ratio_granted_req"]
    profiles = {"embb": {"slice_id": 0, "reward_metric": "tx_brate downlink [Mbps]"},
                "mtc": {"slice_id": 1, "reward_metric": "tx_brate downlink [Mbps]"},
                "urllc": {"slice_id": 2, "reward_metric": "ratio_granted_req"}}

    m = os.path.join(a.upstream, "ml_models")
    agents = [tf.saved_model.load(os.path.join(m, n))
              for n in ("embb_policy", "mtc_policy", "urllc_policy")]
    encoder = tf.keras.models.load_model(os.path.join(m, "encoder.h5"))

    def act(sample, cols_, mdict, rescale_buffer):
        d, prbs, _ = up.split_data(slice_profiles=profiles, data_to_spit=sample[cols_].to_numpy(),
                                   metric_dict=mdict, metric_list=metrics,
                                   n_entries_per_slice=10)
        out = {}
        for i in range(3):
            if len(d[i]) == 0:
                out[i] = (None, None)
                continue
            x = np.array(d[i], dtype="float64")
            if rescale_buffer:
                x[:, 0] /= 100000  # the second division in the released loop
            obs = encoder.predict(np.expand_dims(x, 0)).astype("float32")
            obs = np.append(obs, prbs[i][0]).astype("float32")
            a_ = agents[i].action(up.generate_timestep_for_policy(obs))
            out[i] = (int(a_[0][0][0].numpy()), obs.tolist())
        return out

    np.random.seed(0)
    rows = []
    for it in range(a.iterations):
        sample = data.sample(n=1000).reset_index(drop=True)
        r = act(sample, released_cols, released_dict, True)
        c = act(sample, corrected_cols, corrected_dict, False)
        for i in range(3):
            rows.append({"iteration": it, "slice": SLICES[i], "action_released": r[i][0],
                         "action_corrected": c[i][0],
                         "obs_released": json.dumps(r[i][1]),
                         "obs_corrected": json.dumps(c[i][1])})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    # Encoder inputs are derived from the GPL-3.0 dataset: summarised, not saved per row
    df.drop(columns=["obs_released", "obs_corrected"]).to_csv(a.out, index=False)
    summary = {"tr": a.tr, "iterations": a.iterations, "seed": 0,
               "agent_input": "three encoder outputs, then the PRB input",
               "actions": "0 = round robin, 1 = waterfilling, 2 = proportional fair",
               "slices": {}}
    for s, g in df.groupby("slice"):
        entry = {}
        for mode in ("released", "corrected"):
            obs = np.array([json.loads(x) for x in g["obs_" + mode] if x != "null"])
            if len(obs):
                print(s, mode, "agent input mean", obs.mean(0).round(3).tolist())
            counts = g["action_" + mode].value_counts()
            entry[mode] = {"agent_input_mean": obs.mean(0).round(3).tolist() if len(obs) else None,
                           "action_counts": {str(int(k)): int(v) for k, v in counts.items()}}
        entry["agreement"] = round(float((g.action_released == g.action_corrected).mean()), 3)
        summary["slices"][s] = entry
    for s, g in df.groupby("slice"):
        print(s, "released actions", g.action_released.value_counts().to_dict(),
              "| corrected", g.action_corrected.value_counts().to_dict(),
              "| agreement", round(float((g.action_released == g.action_corrected).mean()), 3))
    if a.summary:
        os.makedirs(os.path.dirname(a.summary) or ".", exist_ok=True)
        with open(a.summary, "w", newline="\n") as f:
            f.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
