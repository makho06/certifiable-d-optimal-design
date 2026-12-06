"""Certifiability sweep for large max-min: vary candidate-pool p and per-group projection dim r,
for V1 (max-min + cardinality) and V3 (max-min + matroid), and record whether the B&B certifies
(status Optimal / dual gap -> 0) and whether a greedy gap survives. Tightening the bound via smaller p
or larger r (NOT more time) is what closes the ~170% dual gap seen at p=120, r=6.

Usage: python probe_rp.py --instances "PATTERN" [--p-list 30,45,60] [--r-list 6,12,18,24]
                          [--G 4] [--k 12] [--time-limit 120] [--out ../results/probe_rp.csv]
"""
import argparse, csv, glob, os, re, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import maxmin_scaling as ms, grouped_synth as gs
from sklearn.cluster import KMeans

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "dopt_fair", "fair_dopt.exe")
TMP = os.path.join(os.environ.get("TEMP", "/tmp"), "rp"); os.makedirs(TMP, exist_ok=True)


def winst(path, A, cost, s2, eps=1.0):
    with open(path, "w") as f:
        f.write(f"{A.shape[0]} {A.shape[1]}\n{eps}\n")
        for i in range(A.shape[0]):
            f.write(f"{cost[i]:.6g} {s2[i]:.6g} " + " ".join(f"{x:.6g}" for x in A[i]) + "\n")


def field(t, key, default=""):
    m = re.search(rf"(^|\s){key}=([^\s]+)", t); return m.group(2) if m else default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--p-list", default="30,45,60")
    ap.add_argument("--r-list", default="6,12,18,24")
    ap.add_argument("--G", type=int, default=4); ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--time-limit", type=float, default=120.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "probe_rp.csv"))
    a = ap.parse_args()
    paths = sorted({p for pat in a.instances.split(",") for p in glob.glob(pat.strip())})
    plist = [int(x) for x in a.p_list.split(",")]
    rlist = [int(x) for x in a.r_list.split(",")]
    rows = []
    print(f"{'instance':22s} {'p':>3s} {'r':>3s} {'var':3s} {'status':9s} {'dual%':>8s} {'greedy%':>8s} {'time':>6s}", flush=True)
    for path in paths:
        name = os.path.basename(path)
        inst = ms.read_instance(path)
        A0, c0, s0 = np.asarray(inst["A"]), np.asarray(inst["cost"]), np.asarray(inst["sigma2"])
        for p in plist:
            if p > len(A0): continue
            A, c, s = A0[:p], c0[:p], s0[:p]
            ip = os.path.join(TMP, f"{name}_p{p}.txt"); winst(ip, A, c, s)
            lab = KMeans(a.G, n_init=4, random_state=0).fit_predict(A)
            sizes = [int((lab == g).sum()) for g in range(a.G)]
            caps = gs.clip_caps(gs.caps_balanced(a.G, a.k), sizes, a.k)
            mat = os.path.join(TMP, f"{name}_p{p}.mat"); gs.write_matroid_file(mat, lab, caps)
            for r in rlist:
                if r > A.shape[1]: continue
                Ws = gs.subpop_projections(A, lab, a.G, r)
                obj = os.path.join(TMP, f"{name}_p{p}_r{r}.grp"); gs.write_groups_file(obj, [A @ W for W in Ws])
                for var, extra in (("V1", ["--card", str(a.k)]), ("V3", ["--matroid", mat])):
                    args = [EXE, ip, "--groups-file", obj, "--normalized", "--greedy",
                            "--time-limit", str(a.time_limit)] + extra
                    t = subprocess.run(args, capture_output=True, text=True).stdout
                    row = dict(instance=name, d=A.shape[1], p=p, r=r, G=a.G, k=a.k, variant=var,
                               status=field(t, "status"), dual_gap_pct=field(t, "opt_gap_percent"),
                               greedy_gap_pct=field(t, "greedy_gap_percent"),
                               time_s=field(t, "solve_time_seconds"), nodes=field(t, "nodes"),
                               maxmin=field(t, "maxmin"))
                    rows.append(row)
                    print(f"{name:22s} {p:3d} {r:3d} {var:3s} {row['status']:9s} "
                          f"{str(row['dual_gap_pct'])[:8]:>8} {str(row['greedy_gap_pct'])[:8]:>8} {str(row['time_s'])[:6]:>6}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
