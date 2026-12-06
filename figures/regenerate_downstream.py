"""Recompute the downstream tables of the paper from results/ and print them next to the printed values.

  Table 3                 Intel Berkeley ridge (intel_ridge.csv) and California Housing ridge (california_ridge.csv)
  Table 4                 Intel Berkeley logistic (intel_logistic.csv)
  Appendix tables         California Gamma (california_gamma.csv), and the per-budget breakdowns of all four
                          (--by-budget)

Each table row averages the split-level rows of one dataset x constraint x objective, over all budgets
(k for quotas, beta for knapsack), splits and quota regimes:
  gap            mean of greedy_gap_pct, greedy's relative log-det gap to the certified optimum (to the best
                 incumbent on runs that hit the time limit, which makes it a lower bound)
  ridge tables   gains = greedy_gain_pct / random_gain_pct, the relative reduction of test RMSE (worst-group RMSE
                 for maximin) achieved by the exact design
  logistic       gains = ((1 - acc_base) - (1 - acc_exact)) / (1 - acc_base) * 100, the relative reduction of test
                 classification error
  +- sd          sample SD for the Intel rows and population SD for the California rows, as printed in the paper

Usage: python regenerate_downstream.py [--results ../results] [--by-budget]
"""
import argparse
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

PAPER = {
    "Table 3: Intel ridge": {
        ("temperature", "knapsack", "plain"): "6.4, +6.2+-13.1, +6.7+-11.2",
        ("temperature", "matroid", "plain"): "~0.0, +3.1+-7.2, +27.3+-15.7",
        ("humidity", "knapsack", "plain"): "9.5, +7.5+-7.0, -0.6+-4.7",
        ("humidity", "matroid", "plain"): "~0.0, +0.9+-3.1, +18.9+-13.6",
        ("temperature", "knapsack", "maximin"): "27.8 (6/15 certified), +14.7+-14.1, +12.3+-16.6",
        ("temperature", "matroid", "maximin"): "3.1, +5.6+-13.2, +11.1+-23.8",
        ("humidity", "knapsack", "maximin"): "13.4, -5.8+-14.0, +7.3+-11.9",
        ("humidity", "matroid", "maximin"): "1.5, +7.5+-20.9, +23.8+-22.5",
    },
    "Table 3: California ridge": {
        (None, "knapsack", "plain"): "8.8, +3.2+-15.1, +12.2+-13.0",
        (None, "matroid", "plain"): "~0.0, -0.9+-3.6, 0.0+-7.6",
        (None, "knapsack", "maximin"): "6.3, +15.5+-13.5, +22.5+-9.6",
        (None, "matroid", "maximin"): "0.4, -4.4+-13.1, +0.8+-13.6",
    },
    "Table 4: Intel logistic": {
        ("temperature", "knapsack", "plain"): "20.8, +20.2+-14.7, +14.5+-10.1",
        ("temperature", "matroid", "plain"): "~0.0, +0.07+-0.23, +4.0+-7.6",
        ("humidity", "knapsack", "plain"): "31.2, +37.5+-8.2, +27.8+-7.3",
        ("humidity", "matroid", "plain"): "~0.0, +4.9+-4.6, +11.1+-6.7",
        ("temperature", "knapsack", "maximin"): "44.2 (10/15 certified), +1.7+-16.6, -5.4+-10.3",
        ("temperature", "matroid", "maximin"): "3.3, +2.7+-6.8, -3.9+-8.7",
        ("humidity", "knapsack", "maximin"): "21.7, +11.0+-9.1, -2.1+-16.3",
        ("humidity", "matroid", "maximin"): "2.2, +5.8+-6.8, +5.5+-8.4",
    },
    "Appendix: California Gamma": {
        (None, "knapsack", "plain"): "3.9, -3.3+-16.0, +28.8+-24.4",
        (None, "matroid", "plain"): "0.3, +0.8+-5.4, +18.8+-14.7",
        (None, "knapsack", "maximin"): "2.9, +13.6+-30.8, +29.0+-32.9",
        (None, "matroid", "maximin"): "0.1, -0.6+-8.9, +3.7+-44.4",
    },
}
# table -> (results file, metric kind, SD convention)
SOURCES = {
    "Table 3: Intel ridge": ("intel_ridge.csv", "ridge", 1),
    "Table 3: California ridge": ("california_ridge.csv", "ridge", 0),
    "Table 4: Intel logistic": ("intel_logistic.csv", "logistic", 1),
    "Appendix: California Gamma": ("california_gamma.csv", "ridge", 0),
}


def err_gain(exact_acc, base_acc):
    return ((1 - base_acc) - (1 - exact_acc)) / (1 - base_acc) * 100.0


def load(R, name, kind):
    d = pd.read_csv(os.path.join(R, name))
    if kind == "logistic":
        d["greedy_gain_pct"] = err_gain(d.exact_accuracy, d.greedy_accuracy)
        d["random_gain_pct"] = err_gain(d.exact_accuracy, d.random_accuracy)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--by-budget", action="store_true", help="also print the per-budget appendix breakdowns")
    a = ap.parse_args()
    for table, rows in PAPER.items():
        name, kind, ddof = SOURCES[table]
        d = load(a.results, name, kind)
        print("=" * 112)
        print(f"{table}   ({name})   gap %, gain over greedy, gain over random (mean +- sd)")
        print("=" * 112)
        for (var, cons, obj), paper in rows.items():
            x = d[(d.constraint == cons) & (d.objective == obj)]
            if var is not None:
                x = x[x.variable == var]
            label = "/".join(s for s in (var, cons, obj) if s)
            print(f"{label:30s} n={len(x):<3d} gap={x.greedy_gap_pct.mean():6.2f}  "
                  f"greedy={x.greedy_gain_pct.mean():+6.2f}+-{x.greedy_gain_pct.std(ddof=ddof):5.2f}  "
                  f"random={x.random_gain_pct.mean():+6.2f}+-{x.random_gain_pct.std(ddof=ddof):5.2f}   paper: {paper}")
            if a.by_budget:
                key = "k" if cons == "matroid" else "budget_frac"
                for b, y in x.groupby(key):
                    print(f"    {key}={b:<5g} n={len(y):<3d} gap={y.greedy_gap_pct.mean():6.2f}  "
                          f"greedy={y.greedy_gain_pct.mean():+6.2f}  random={y.random_gain_pct.mean():+6.2f}")
        print()


if __name__ == "__main__":
    main()
