"""Measured outcomes for every slicing action, from the ColO-RAN dataset.

ColO-RAN ran 28 RBG allocations x 3 scheduling policies on 7 base stations (Polese et al.,
IEEE TMC 2022; GPL-3.0). Each (allocation, policy) pair is an *action* here. For every action
the processed reports from oran-kpi-analytics (steady state, mislabelled streams removed) are
cut into 30 s windows per base station; one window gives one sample of what the action
delivers:
  embb_mbps, mtc_mbps, urllc_mbps   total slice downlink throughput on the base station
  urllc_delay_ms                     median Little's-law queueing delay of URLLC reports
                                     (an estimate from buffer and rate, not a measured latency)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from orankpi.config import COLORAN_RBG_CONFIG

SQL = """
WITH w AS (
  SELECT sched_dir AS policy, tr, exp, bs, slice_id, floor(t_s / 30)::INT AS win,
         imsi, avg(dl_mbps) AS mbps, approx_quantile(queue_delay_ms, 0.5) AS qd
  FROM active WHERE dataset = 'coloran' GROUP BY ALL)
SELECT policy, tr, exp, bs, win,
       sum(mbps) FILTER (WHERE slice_id = 0) AS embb_mbps,
       sum(mbps) FILTER (WHERE slice_id = 1) AS mtc_mbps,
       sum(mbps) FILTER (WHERE slice_id = 2) AS urllc_mbps,
       median(qd) FILTER (WHERE slice_id = 2) AS urllc_delay_ms,
       count(DISTINCT imsi) AS ues
FROM w GROUP BY ALL
"""


def build(processed: Path, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_parquet(cache)
    from orankpi.db import connect

    con = connect(processed, memory_limit="2GB", threads=2)
    parts = [con.sql(SQL.replace("WHERE dataset = 'coloran'",
                                 f"WHERE dataset = 'coloran' AND tr = {tr}")).df()
             for tr in range(28)]
    df = pd.concat(parts, ignore_index=True).dropna()
    df = df[df.ues >= 5]  # windows where most of the base station's 6 UEs reported
    df["action"] = df.tr * 3 + df.policy
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def action_table() -> pd.DataFrame:
    rows = []
    for tr, rbg in COLORAN_RBG_CONFIG.items():
        for p, name in enumerate(("RR", "WF", "PF")):
            rows.append({"action": int(tr[2:]) * 3 + p, "tr": int(tr[2:]), "policy": name,
                         "rbg_embb": rbg[0], "rbg_mtc": rbg[1], "rbg_urllc": rbg[2]})
    return pd.DataFrame(rows).sort_values("action").reset_index(drop=True)


def reward(df: pd.DataFrame, w_delay: float = 0.02) -> np.ndarray:
    """Default objective: proportional-fair utility of slice throughput minus a URLLC delay
    penalty (w_delay per ms of estimated queueing delay)."""
    return (np.log1p(df.embb_mbps) + np.log1p(10 * df.mtc_mbps) + np.log1p(10 * df.urllc_mbps)
            - w_delay * df.urllc_delay_ms).to_numpy()
