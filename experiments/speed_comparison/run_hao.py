"""Our knapsack B&B versus the exact submodular-knapsack solver of Hao et al. (2025, submodKC), to which we added a
D-optimal log-det oracle.
Solvers:  ours          = knap_dopt
          hao-<alg>-<o> = submodKC, alg in {basic-fk, dual-rs}, oracle o in {logdet (inverse cached),
                          logdetq (inverse + all quadratic forms kept up to date, i.e. threaded like ours)}
Budget B = beta * sum of the instance's cost column (same rule as knap_dopt --budget-frac).
Build the patched solver first (build_third_party.sh), or set HAO_EXE.
Usage:  python run_hao.py validate                            # small instances, check that optima agree
        python run_hao.py race [--time-limit 300] [--jobs 4]  # resumable, writes results/hao_race.csv
"""
import argparse, csv, os, random, re, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, "..", ".."))   # repository root
OURS = os.path.join(PKG, "experiments", "dopt_knap", "knap_dopt.exe")
HAO = os.environ.get("HAO_EXE", os.path.join(HERE, "build", "submodKC_logdet.exe"))
INST = os.path.join(PKG, "experiments", "dopt", "instances")
SOLVERS = ["ours", "hao-basic-fk-logdet", "hao-dual-rs-logdet", "hao-basic-fk-logdetq", "hao-dual-rs-logdetq"]

def total_weight(path):
    tok = []
    for line in open(path, encoding="utf-8"):
        line = line.split("#")[0]
        tok += [float(x) for x in line.split()]
    p, d = int(tok[0]), int(tok[1])
    return sum(tok[3 + i * (d + 2)] for i in range(p)), p, d

def run(solver, path, beta, tl, ours=None):
    W, p, d = total_weight(path)
    if solver == "ours":
        out = subprocess.run([ours or OURS, path, "--budget-frac", repr(beta), "--time-limit", str(tl)],
                             capture_output=True, text=True, timeout=tl + 120).stdout
        g = lambda k: (re.search(r"(?:^|\s)" + k + r"=([^\s]+)", out) or [None, ""])[1]
        return dict(value=g("logdet"), nodes=g("nodes"), time=g("solve_time_seconds"),
                    status=g("status"), note="")
    _, alg1, alg2, oracle = solver.split("-")
    out = subprocess.run([HAO, "-i", path, "-f", oracle, "-a", f"{alg1}-{alg2}", "-w", repr(beta * W),
                          "-t", str(tl)], capture_output=True, text=True, timeout=tl + 120).stdout
    g = lambda k: (re.search(k + r":\s*([^\s]+)", out) or [None, ""])[1]
    t = g("running time").rstrip("s")
    stop = g("early_stop")
    return dict(value=g("best_val"), nodes=g("searched nodes"), time=t,
                status=("TimeLimit" if stop == "1" else "Optimal") if stop else "Error",
                note="val_mismatch" if "best_val is not correct" in out else "")

def validate():
    cases = [(os.path.join(INST, "small", f), b) for f in sorted(os.listdir(os.path.join(INST, "small")))
             for b in (0.2, 0.35, 0.5)]
    bad = 0
    for path, b in cases:
        res = {s: run(s, path, b, 60) for s in SOLVERS}
        ref = float(res["ours"]["value"])
        line = []
        for s in SOLVERS[1:]:
            v = float(res[s]["value"]); ok = abs(v - ref) <= 1e-6 * max(1, abs(ref))
            bad += not ok
            line.append(("ok" if ok else f"MISMATCH {v:.6f}") + (" " + res[s]["note"] if res[s]["note"] else ""))
        print(f"{os.path.basename(path):26s} b={b:<4} ours={ref:.6f} | " + " | ".join(line), flush=True)
    print(f"validation: {len(cases)} cases x {len(SOLVERS)-1} Hao configs, mismatches={bad}")

def race_jobs():
    J = []
    for name in ["small/lowrank_p18_d8_s1.txt", "small/clustered_p18_d8_s1.txt",
                 "small/iid_p20_d10_s1.txt", "medium/iid_p30_d12_s1.txt"]:
        J += [("small", os.path.join(INST, name), b) for b in (0.2, 0.35)]
    for name in ["intel_temp_d12.txt", "intel_temp_d16.txt", "intel_temp_d20.txt"]:
        J += [("intel", os.path.join(INST, "real", name), b) for b in (0.2, 0.35)]
    for name in open(os.path.join(HERE, "large_list.txt")).read().split():
        J += [("large", os.path.join(INST, "mod", name), b) for b in (0.1, 0.2)]
    return J

def race(tl, jobs, out, ours=None):
    fields = ["set", "instance", "budget_frac", "solver", "status", "value", "nodes", "time", "note"]
    done = set()
    if os.path.exists(out):
        done = {(r["instance"], r["budget_frac"], r["solver"]) for r in csv.DictReader(open(out, encoding="utf-8"))}
    todo = [(s, f, b, sv) for (s, f, b) in race_jobs() for sv in SOLVERS
            if (os.path.basename(f), str(b), sv) not in done]
    random.Random(11).shuffle(todo)
    print(f"{len(todo)} runs to do, time limit {tl}s, {jobs} parallel", flush=True)
    lock = threading.Lock()
    def one(job):
        s, f, b, sv = job
        try:
            r = run(sv, f, b, tl, ours)
        except subprocess.TimeoutExpired:
            r = dict(value="", nodes="", time=str(tl), status="Hung", note="")
        row = dict(set=s, instance=os.path.basename(f), budget_frac=b, solver=sv, **r)
        with lock:
            new = not os.path.exists(out)
            with open(out, "a", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                if new: w.writeheader()
                w.writerow(row)
            print(f"{s:5s} {row['instance']:26s} b={b:<4} {sv:22s} {row['status']:9s} val={row['value']:>10s} "
                  f"nodes={row['nodes']:>10s} t={row['time']}", flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        list(ex.map(one, todo))
    print("DONE", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "race"])
    ap.add_argument("--time-limit", type=float, default=300)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(PKG, "results", "hao_race.csv"))
    ap.add_argument("--ours", default=None, help="path to our solver binary (default: experiments/dopt_knap/knap_dopt.exe)")
    a = ap.parse_args()
    validate() if a.mode == "validate" else race(a.time_limit, a.jobs, a.out, a.ours)
