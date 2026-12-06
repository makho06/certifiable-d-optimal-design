"""Median solve time of every solver variant on the 36 large synthetic knapsack runs (18 instances x beta 0.1, 0.2;
p = 60-80, d = 60-80; 300 s limit).

Statistic: the median wall-clock time over all 36 runs, counting runs that hit the time limit as infinitely slow.
Every variant certifies more than half of the runs, so each median is a certified time. Ratios divide each
variant's median by ours. Against each code's fastest variant with the cached log-det oracle: Hao et al.
(basic-fk) 2.7x, Muench & Raach (LEa+EP+CR) 5.2x. "logdetq" is Hao et al.'s code with our threaded updates.

Usage: python analyze_speed.py [results/hao_race.csv] [results/mr_race.csv]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results")
hao = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "hao_race.csv"))
mr = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else os.path.join(RES, "mr_race.csv"))
LABEL = {
    "ours": "ours (knap_dopt)",
    "hao-basic-fk-logdet": "Hao et al., basic + fractional-knapsack bound, cached oracle",
    "hao-dual-rs-logdet": "Hao et al., dual + refined search, cached oracle",
    "hao-basic-fk-logdetq": "Hao et al., basic, with our threaded updates",
    "hao-dual-rs-logdetq": "Hao et al., dual + refined search, with our threaded updates",
    "mr-basic-plain": "Muench & Raach, Algorithm 1, Cholesky per call",
    "mr-best-plain": "Muench & Raach, LEa+EP+CR, Cholesky per call",
    "mr-basic-cached": "Muench & Raach, Algorithm 1, cached oracle",
    "mr-best-cached": "Muench & Raach, LEa+EP+CR, cached oracle",
}


def table(d, src):
    x = d[d.set == "large"].copy()
    x["t"] = np.where(x.status == "Optimal", pd.to_numeric(x.time, errors="coerce"), np.inf)
    rows = []
    for s, g in x.groupby("solver"):
        rows.append(dict(source=src, solver=s, runs=len(g), certified=int((g.status == "Optimal").sum()),
                         median_time_s=g.t.median()))
    return pd.DataFrame(rows)


t = pd.concat([table(hao, "hao_race.csv"), table(mr, "mr_race.csv")], ignore_index=True)
for src, g in t.groupby("source"):
    ours = g.loc[g.solver == "ours", "median_time_s"].iloc[0]
    t.loc[g.index, "ratio_to_ours"] = g.median_time_s / ours
t["description"] = t.solver.map(LABEL)
pd.set_option("display.width", 200)
print(t.round(3).to_string(index=False))
print("\nours is timed in both files. In mr_race.csv every solver, ours included, runs on integer-weight copies of the\n"
      "instances (weights x 1e6, rounded), because Muench & Raach's code stores weights as integers.")
