"""Our knapsack B&B versus the exact submodular-knapsack solver of Muench & Raach (2025), to which we added a
D-optimal log-det oracle, on identical integer-cost instances.

Their solver stores costs and the budget as integers, so each instance is rewritten with c_int = round(1e6 * c)
and B_int = floor(beta * sum(c_int)); candidates with zero cost and zero features are dropped (their bound and
ordering divide by the cost). Our solver runs on the same integer file with --budget B_int, so both solve exactly
the same problem.

Solvers:  ours                knap_dopt
          mr-<alg>-<oracle>    alg: basic (their Algorithm 1, solver 0) or best (LE^a+EP+CR, solver 7)
                               oracle: plain (Cholesky per call) or cached (inverse memoized, O(d^2) per gain)
Their code returns no incumbent on a timeout, so timeouts carry no value.

Build the patched solver first (build_third_party.sh), or set MR_EXE.
Usage:  python run_mr.py validate
        python run_mr.py race [--time-limit 300] [--jobs 4]    # resumable, writes results/mr_race.csv
"""
import argparse, csv, math, os, random, re, subprocess, threading
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, "..", ".."))   # repository root
OURS = os.path.join(PKG, "experiments", "dopt_knap", "knap_dopt.exe")
MR = os.environ.get("MR_EXE", os.path.join(HERE, "build", "mr_logdet.exe"))
INT_DIR = os.path.join(HERE, "instances_int")
INST = os.path.join(PKG, "experiments", "dopt", "instances")
SCALE = 1e6
SOLVERS = ["ours", "mr-basic-plain", "mr-best-plain", "mr-basic-cached", "mr-best-cached"]
MR_ALG = {"basic": "0", "best": "7"}
MR_ORACLE = {"plain": "3", "cached": "4"}


def to_int_instance(src, beta):
    """Write the integer-weight copy of src (once) and return (path, B_int, dropped)."""
    tok = []
    for line in open(src, encoding="utf-8"):
        tok += [float(x) for x in line.split("#")[0].split()]
    p, d, eps = int(tok[0]), int(tok[1]), tok[2]
    rows = [tok[3 + i * (d + 2): 3 + (i + 1) * (d + 2)] for i in range(p)]
    keep = [r for r in rows if not (r[0] == 0 and all(v == 0 for v in r[2:]))]
    w_int = [int(round(r[0] * SCALE)) for r in keep]
    os.makedirs(INT_DIR, exist_ok=True)
    out = os.path.join(INT_DIR, os.path.basename(src))
    if not os.path.exists(out):
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"# integer-weight copy of {os.path.basename(src)} (weights x {SCALE:g}, empty candidates dropped)\n")
            f.write(f"{len(keep)} {d}\n{eps!r}\n")
            for r, w in zip(keep, w_int):
                f.write(f"{w} {r[1]!r} " + " ".join(repr(v) for v in r[2:]) + "\n")
    return out, int(math.floor(beta * sum(w_int))), p - len(keep)


def run(solver, path, B, tl):
    if solver == "ours":
        out = subprocess.run([OURS, path, "--budget", str(B), "--time-limit", str(tl)],
                             capture_output=True, text=True, timeout=tl + 120).stdout
        g = lambda k: (re.search(r"(?:^|\s)" + k + r"=([^\s]+)", out) or [None, ""])[1]
        return dict(value=g("logdet"), nodes=g("nodes"), time=g("solve_time_seconds"), status=g("status"))
    _, alg, oracle = solver.split("-")
    out = subprocess.run([MR, str(B), MR_ORACLE[oracle], MR_ALG[alg], path, str(int(tl))],
                         capture_output=True, text=True, timeout=tl + 120).stdout
    m = re.search(r"optimal solution value:\s*([^\s]+)\s+running time:\s*([^\s]+)\s+considered nodes:\s*([^\s]+)", out)
    to = re.search(r"timed_out:\s*(\d)", out)
    if not m:
        return dict(value="", nodes="", time="", status="Error")
    timed_out = (to and to.group(1) == "1")
    return dict(value="" if timed_out else m.group(1), nodes=m.group(3), time=m.group(2),
                status="TimeLimit" if timed_out else "Optimal")


def validate():
    bad, n = 0, 0
    for name in sorted(os.listdir(os.path.join(INST, "small"))):
        for beta in (0.2, 0.35, 0.5):
            path, B, _ = to_int_instance(os.path.join(INST, "small", name), beta)
            res = {s: run(s, path, B, 60) for s in SOLVERS}
            ref = float(res["ours"]["value"])
            marks = []
            for s in SOLVERS[1:]:
                v = res[s]["value"]
                ok = v != "" and abs(float(v) - ref) <= 1e-5 * max(1.0, abs(ref))
                bad += not ok; n += 1
                marks.append("ok" if ok else f"MISMATCH({v})")
            print(f"{name:26s} b={beta:<4} ours={ref:.6f} | " + " | ".join(marks), flush=True)
    print(f"validation: {n} comparisons, mismatches={bad}")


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


def race(tl, jobs, out):
    fields = ["set", "instance", "budget_frac", "B_int", "dropped", "solver", "status", "value", "nodes", "time"]
    done = set()
    if os.path.exists(out):
        done = {(r["instance"], r["budget_frac"], r["solver"]) for r in csv.DictReader(open(out, encoding="utf-8"))}
    todo = []
    for s, f, b in race_jobs():
        path, B, dropped = to_int_instance(f, b)
        todo += [(s, path, b, B, dropped, sv) for sv in SOLVERS if (os.path.basename(f), str(b), sv) not in done]
    random.Random(13).shuffle(todo)
    print(f"{len(todo)} runs to do, time limit {tl}s, {jobs} parallel", flush=True)
    lock = threading.Lock()

    def one(job):
        s, path, b, B, dropped, sv = job
        try:
            r = run(sv, path, B, tl)
        except subprocess.TimeoutExpired:
            r = dict(value="", nodes="", time=str(tl), status="Hung")
        row = dict(set=s, instance=os.path.basename(path), budget_frac=b, B_int=B, dropped=dropped, solver=sv, **r)
        with lock:
            new = not os.path.exists(out)
            with open(out, "a", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                if new:
                    w.writeheader()
                w.writerow(row)
            print(f"{s:5s} {row['instance']:26s} b={b:<4} {sv:16s} {row['status']:9s} val={row['value']:>10s} "
                  f"nodes={row['nodes']:>10s} t={row['time']}", flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        list(ex.map(one, todo))
    print("DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "race"])
    ap.add_argument("--time-limit", type=float, default=300)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(PKG, "results", "mr_race.csv"))
    a = ap.parse_args()
    validate() if a.mode == "validate" else race(a.time_limit, a.jobs, a.out)
