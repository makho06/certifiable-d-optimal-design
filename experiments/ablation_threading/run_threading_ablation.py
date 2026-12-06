"""Threading ablation (Section C2 of the synthetic experiments): threaded rank-one updates versus refactorizing at
every node.

Both dopt_knap and fair_dopt rebuild their state from scratch every 32 nodes to bound rounding drift. Their
--no-thread flag runs that same rebuild at every node instead, so the two modes share all numerical code and differ
only in per-node cost. For each configuration the script runs both modes, checks that runs certifying in both
modes explore the same number of nodes, and reports the ratio of nodes per second.

Throughput depends on the machine; reruns reproduce the size of the effect, not the exact nodes per second.
Instances: experiments/dopt/instances/large/iid_p120_d40_s{1,2}.txt.

Usage: python run_threading_ablation.py [--time-limit 60]    (writes results/ablation_threading.csv)
"""
import argparse, csv, glob, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS_DIR = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))            # repository root
KNAP_EXE = os.path.join(EXPERIMENTS_DIR, "dopt_knap", "knap_dopt.exe")
FAIR_EXE = os.path.join(EXPERIMENTS_DIR, "dopt_fair", "fair_dopt.exe")
LARGE_DIR = os.path.join(EXPERIMENTS_DIR, "dopt", "instances", "large")


def field(text, key, default=""):
    m = re.search(rf"(^|\s){key}=([^\s]+)", text)
    return m.group(2) if m else default


def run(cmd, timeout=120):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return (r.stdout or "") + (r.stderr or "")


def find_large_dir():
    if os.path.isdir(LARGE_DIR) and glob.glob(os.path.join(LARGE_DIR, "*_d40_*.txt")):
        return LARGE_DIR
    return None


def ablate_knap(inst, budget_frac, time_limit, rows):
    for mode, extra in (("threaded", []), ("no-thread", ["--no-thread"])):
        t = run([KNAP_EXE, inst, "--budget-frac", str(budget_frac), "--time-limit", str(time_limit)] + extra,
                timeout=time_limit + 30)
        rows.append(dict(solver="dopt_knap", instance=os.path.basename(inst), config=f"bf={budget_frac}",
                         mode=mode, status=field(t, "status"), nodes=field(t, "nodes"),
                         nodes_per_second=field(t, "nodes_per_second"), time_s=field(t, "solve_time_seconds")))


def ablate_fair(inst, k, time_limit, rows):
    for mode, extra in (("threaded", []), ("no-thread", ["--no-thread"])):
        t = run([FAIR_EXE, inst, "--card", str(k), "--groups", "2", "--normalized",
                "--time-limit", str(time_limit)] + extra, timeout=time_limit + 30)
        rows.append(dict(solver="fair_dopt", instance=os.path.basename(inst), config=f"card={k}",
                         mode=mode, status=field(t, "status"), nodes=field(t, "nodes"),
                         nodes_per_second=field(t, "nodes_per_second"), time_s=field(t, "solve_time_seconds")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--large-dir", default=None, help="directory with iid_p120_d40_s*.txt instances")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "ablation_threading.csv"))
    args = ap.parse_args()

    if not os.path.exists(KNAP_EXE):
        sys.exit(f"missing {KNAP_EXE}; run build.bat (or build.sh) first")
    if not os.path.exists(FAIR_EXE):
        sys.exit(f"missing {FAIR_EXE}; run build.bat (or build.sh) first")

    large_dir = args.large_dir or find_large_dir()
    if large_dir is None:
        sys.exit(f"no iid_p120_d40 instances found in {LARGE_DIR}")

    rows = []
    insts = sorted(glob.glob(os.path.join(large_dir, "iid_p120_d40_s*.txt")))[:2]
    print(f"using {len(insts)} instance(s) from {large_dir}", flush=True)
    for inst in insts:
        for bf in (0.1, 0.2):
            ablate_knap(inst, bf, args.time_limit, rows)
            print(f"dopt_knap {os.path.basename(inst)} bf={bf}: done", flush=True)
        for k in (8, 12):
            ablate_fair(inst, k, args.time_limit, rows)
            print(f"fair_dopt {os.path.basename(inst)} card={k}: done", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # summary. Node-count parity is a CORRECTNESS check and only applies to configs that ran to
    # completion (status=Optimal) in both modes: at a fixed wall-clock time limit, a TimeLimit
    # run naturally explores a different number of nodes per mode (the faster mode gets further
    # in the same budget), which is expected and not a discrepancy.
    print("\n=== summary ===")
    by_key = {}
    for r in rows:
        by_key.setdefault((r["solver"], r["instance"], r["config"]), {})[r["mode"]] = r
    ok = checked = tot = 0
    for (solver, inst, cfg), modes in by_key.items():
        if "threaded" not in modes or "no-thread" not in modes:
            continue
        tot += 1
        a, b = modes["threaded"], modes["no-thread"]
        try:
            ratio = float(a["nodes_per_second"]) / float(b["nodes_per_second"])
        except (ValueError, ZeroDivisionError):
            ratio = float("nan")
        if a["status"] == "Optimal" and b["status"] == "Optimal":
            checked += 1
            same_nodes = a["nodes"] == b["nodes"]
            ok += same_nodes
            flag = "OK, both certified, identical tree" if same_nodes else "NODE COUNT MISMATCH (unexpected)"
        else:
            flag = f"both hit the time limit ({a['status']}/{b['status']}); node counts differ by design"
        print(f"{solver:10s} {inst:28s} {cfg:8s} nodes={a['nodes']:>7s} vs {b['nodes']:>7s} [{flag}]  "
              f"throughput ratio (threaded/no-thread) = {ratio:5.1f}x")
    print(f"\ncorrectness check (identical search tree, completed runs only): {ok}/{checked}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
