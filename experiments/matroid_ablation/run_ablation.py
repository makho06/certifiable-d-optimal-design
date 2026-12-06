"""Ablation of the partition-matroid bound on identical instances.

The 40 configurations are the p = 60 (Mat+Maximin) runs of Table 1: the first 60 candidates of each d = 40 and
d = 60 instance in experiments/dopt/instances/matroid, KMeans(G=4, n_init=4, random_state=0) strata, balanced
quotas for k = 12, and per-stratum PCA objective groups with r in {6, 12, 18, 24}. Each is solved twice with the
same binary and time limit:
    matroid : the per-stratum bound (Eq. 9), as in the paper
    size    : --size-bound, the cardinality-style bound with budget = total remaining quota

The instance, quota and group files in ./instances are the ones behind the reported results and are reused as
they are. For strata with fewer points than r, the per-stratum PCA returns r - rank arbitrary null-space
directions, which can differ between runs and library builds; --regenerate rebuilds the files anyway.

Usage: python run_ablation.py [--time-limit 120] [--jobs 4] [--regenerate]    (writes results/matroid_bound_ablation.csv)
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, "..", ".."))   # repository root
sys.path.insert(0, os.path.join(PKG, "experiments", "dopt_fair"))
import maxmin_scaling as ms        # noqa: E402
import grouped_synth as gs         # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

EXE = os.path.join(PKG, "experiments", "dopt_fair", "fair_dopt.exe")
INST = os.path.join(PKG, "experiments", "dopt", "instances", "matroid")
WORK = os.path.join(HERE, "instances")
P, G, K, RLIST = 60, 4, 12, (6, 12, 18, 24)


def winst(path, A, cost, s2, eps=1.0):                   # identical formatting to probe_rp.winst
    with open(path, "w") as f:
        f.write(f"{A.shape[0]} {A.shape[1]}\n{eps}\n")
        for i in range(A.shape[0]):
            f.write(f"{cost[i]:.6g} {s2[i]:.6g} " + " ".join(f"{x:.6g}" for x in A[i]) + "\n")


def field(t, key):
    m = re.search(rf"(^|\s){key}=([^\s]+)", t)
    return m.group(2) if m else ""


def build(regenerate=False):
    os.makedirs(WORK, exist_ok=True)
    jobs = []
    names = sorted(f for f in os.listdir(INST) if re.search(r"_d(40|60)_s1\.txt$", f))
    for name in names:
        inst = ms.read_instance(os.path.join(INST, name))
        A, c, s = (np.asarray(inst[k])[:P] for k in ("A", "cost", "sigma2"))
        ip = os.path.join(WORK, f"{name}_p{P}.txt")
        if regenerate or not os.path.exists(ip):
            winst(ip, A, c, s)
        lab = KMeans(G, n_init=4, random_state=0).fit_predict(A)
        sizes = [int((lab == g).sum()) for g in range(G)]
        caps = gs.clip_caps(gs.caps_balanced(G, K), sizes, K)
        mat = os.path.join(WORK, f"{name}_p{P}.mat")
        if regenerate or not os.path.exists(mat):
            gs.write_matroid_file(mat, lab, caps)
        for r in RLIST:
            if r > A.shape[1]:
                continue
            obj = os.path.join(WORK, f"{name}_p{P}_r{r}.grp")
            if regenerate or not os.path.exists(obj):
                Ws = gs.subpop_projections(A, lab, G, r)
                gs.write_groups_file(obj, [A @ W for W in Ws])
            for bound, extra in (("matroid", []), ("size", ["--size-bound"])):
                jobs.append(dict(instance=name, d=A.shape[1], r=r, bound=bound,
                                 cmd=[EXE, ip, "--groups-file", obj, "--normalized", "--greedy", "--matroid", mat] + extra))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-limit", type=float, default=120.0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(PKG, "results", "matroid_bound_ablation.csv"))
    ap.add_argument("--regenerate", action="store_true", help="rebuild ./instances from the source instances")
    a = ap.parse_args()
    jobs = build(a.regenerate)
    print(f"{len(jobs)} runs ({len(jobs) // 2} configurations x 2 bounds), {a.time_limit}s, {a.jobs} parallel", flush=True)
    fields = ["instance", "d", "p", "r", "bound", "status", "dual_gap_pct", "greedy_gap_pct", "nodes", "time_s", "maxmin"]
    lock = threading.Lock()
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()

        def one(j):
            t = subprocess.run(j["cmd"] + ["--time-limit", str(a.time_limit)], capture_output=True, text=True).stdout
            row = dict(instance=j["instance"], d=j["d"], p=P, r=j["r"], bound=j["bound"], status=field(t, "status"),
                       dual_gap_pct=field(t, "opt_gap_percent"), greedy_gap_pct=field(t, "greedy_gap_percent"),
                       nodes=field(t, "nodes"), time_s=field(t, "solve_time_seconds"), maxmin=field(t, "maxmin"))
            with lock:
                w.writerow(row); fh.flush()
                print(f"{row['instance']:26s} r={row['r']:<3} {row['bound']:8s} {row['status']:9s} nodes={row['nodes']:>10s} "
                      f"t={row['time_s']}", flush=True)

        with ThreadPoolExecutor(max_workers=a.jobs) as ex:
            list(ex.map(one, jobs))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
