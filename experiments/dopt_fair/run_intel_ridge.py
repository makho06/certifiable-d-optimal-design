"""Intel Berkeley, ridge regression (paper Table 3, Intel rows, and its per-budget appendix table).

For temperature and humidity, every combination of constraint (quotas over six k-means regions, or knapsack),
objective (plain D-optimality or worst-region maximin), budget (k or beta), train/test split and quota regime is
solved exactly and compared with greedy (basic and ratio greedy under knapsack) and random feasible designs by the
test RMSE of a ridge fit on the selected sensors.

Inputs: the instance files and region memberships behind the paper are in intel_ridge_instances/ and are reused
as they are; the test-time readings come from the raw Intel log (experiments/dopt/get_intel_berkeley.bat, or set
INTEL_CSV). Resumable: rows already in --out are skipped and each new row is appended immediately, so the script can be
stopped and restarted.

Usage:  python run_intel_ridge.py --time-limit 600 --out intel_ridge.csv    (run_intel_ridge.bat sets the paper's grid)
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import maxmin_scaling as ms
import intel_utils as it
import matroid_utils as rm
import grouped_synth as gs

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = os.path.dirname(HERE)
EXE = os.path.join(HERE, "fair_dopt.exe")
INTEL_CSV = os.environ.get("INTEL_CSV", os.path.join(EXPERIMENTS, "dopt", "instances", "real", "intel_data.csv"))
G_PLAIN, GROUPING_PLAIN = 1, "modes"
INSTANCE_DIR = os.environ.get("INSTANCE_DIR", os.path.join(HERE, "intel_ridge_instances"))   # saved files, see README
os.makedirs(INSTANCE_DIR, exist_ok=True)

FIELDNAMES = [
    "variable", "constraint", "objective", "split", "d", "G", "cap_regime", "k", "budget_frac",
    "p", "exact_status", "exact_objective", "exact_opt_gap_pct", "exact_nodes", "exact_time",
    "gap_is_lower_bound",
    "exact_metric", "greedy_metric", "greedy_ratio_metric", "random_metric",
    "greedy_gap_pct", "greedy_ratio_gap_pct",
    "greedy_gain_pct", "greedy_ratio_gain_pct", "random_gain_pct",
]


def job_key(j):
    return tuple(str(x) for x in (
        j["variable"], j["constraint"], j["objective"], j.get("cap_regime", ""),
        j.get("k", ""), j.get("budget_frac", ""), j["split"], j["d"], j.get("G", "")))


def load_done(out_path):
    done = set()
    if os.path.exists(out_path):
        import pandas as pd
        df = pd.read_csv(out_path, dtype=str, keep_default_na=False)
        for _, r in df.iterrows():
            done.add((r["variable"], r["constraint"], r["objective"], r["cap_regime"],
                       r["k"], r["budget_frac"], r["split"], r["d"], r["G"]))
    return done


def append_row(out_path, row):
    exists = os.path.exists(out_path)
    with open(out_path, "a", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not exists:
            wr.writeheader()
        wr.writerow({k: row.get(k, "") for k in FIELDNAMES})


def gain_pct(base, exact):
    if base is None or exact is None or not np.isfinite(base) or not np.isfinite(exact) or abs(base) <= 1e-12:
        return float("nan")
    return (base - exact) / base * 100.0


# ------------------------------------------------------------------ per-(variable,split,d) cache
_cache = {}


def get_instance_data(variable, split, d, splits, train_frac, test_frac, cost_scale):
    key = (variable, split, d)
    if key in _cache:
        return _cache[key]
    epochs, X, M, info = it.load_intel_matrix(
        INTEL_CSV, variable)
    tr, te = it.split_bounds(len(epochs), split, splits, train_frac, test_frac)
    Xtr_raw, Mtr = X[tr], M[tr]
    Xte_raw, Mte = X[te], M[te]
    inst_name = f"intel_{variable}_split{split}_d{d}.txt"
    inst_path = os.path.join(INSTANCE_DIR, inst_name)
    pod = _load_or_save_instance(inst_path, lambda path: it.train_pod_instance(Xtr_raw, Mtr, d, path, cost_scale))
    inst = ms.read_instance(inst_path)
    Xtr_c = it.centered_fill(Xtr_raw, Mtr, pod["mean"])
    Xte_c = it.centered_fill(Xte_raw, Mte, pod["mean"])
    feats_p, dims_p, _ = ms.build_groups(inst, G_PLAIN, GROUPING_PLAIN)
    whole = [("regions", np.arange(inst["p"]))]
    result = dict(inst_path=inst_path, inst=inst, Xtr_c=Xtr_c, Xte_c=Xte_c,
                  feats_p=feats_p, dims_p=dims_p, whole=whole)
    _cache[key] = result
    return result


_region_cache = {}


def _load_or_save_instance(inst_path, write_fn):
    """Use the saved instance file if present (the paper's runs used these exact files). The POD fit is still
    recomputed for the centering mean; its instance is written to a scratch file and compared with the saved one."""
    if not os.path.exists(inst_path):
        return write_fn(inst_path)
    scratch = os.path.join(INSTANCE_DIR, "_regenerated", os.path.basename(inst_path))
    os.makedirs(os.path.dirname(scratch), exist_ok=True)
    pod = write_fn(scratch)
    a, b = ms.read_instance(inst_path), ms.read_instance(scratch)
    diff = max(float(np.max(np.abs(np.asarray(a[k]) - np.asarray(b[k])))) for k in ("A", "cost", "sigma2"))
    if diff > 1e-6:
        print(f"WARNING: regenerated {os.path.basename(inst_path)} differs from the saved file by {diff:.2e}; "
              f"using the saved file", flush=True)
    return pod


def _regions_path(inst_path, G):
    return os.path.join(INSTANCE_DIR, f"regions_{os.path.splitext(os.path.basename(inst_path))[0]}_G{G}.txt")


def get_regions(inst_path, inst, G):
    """Region partition for the maximin objective and the matroid strata. Memberships are read from the saved
    regions_*.txt file when present; otherwise they are computed (k-means on unit-normalized features) and saved.
    k-means is sensitive to last-digit rounding on these data, so the saved files are what makes runs repeatable."""
    key = (inst_path, G)
    if key in _region_cache:
        return _region_cache[key]
    path = _regions_path(inst_path, G)
    A = np.asarray(inst["A"])
    if os.path.exists(path):
        lab = np.loadtxt(path, dtype=int).reshape(-1)
        assert len(lab) == inst["p"], f"{path}: {len(lab)} labels for {inst['p']} candidates"
        members = [np.where(lab == g)[0] for g in range(int(lab.max()) + 1)]
    else:
        _, _, projectors = ms.build_groups(inst, G, "regions")
        members = [np.asarray(pl, dtype=int) for _, pl in projectors]
        lab = rm.labels_from_partition(inst["p"], members)
        np.savetxt(path, np.asarray(lab, dtype=int), fmt="%d")
    feats = [A @ A[m].T for m in members]
    dims = [len(m) for m in members]
    result = (feats, dims, members, np.asarray(lab, dtype=int), len(members))
    _region_cache[key] = result
    return result


# ------------------------------------------------------------------------- 4 cells
def run_plain_matroid(job, args, out_path):
    d = get_instance_data(job["variable"], job["split"], job["d"], args.splits,
                           args.train_frac, args.test_frac, args.cost_scale)
    feats, dims, members, lab, Geff = get_regions(d["inst_path"], d["inst"], job["G"])
    caps = rm.build_caps(lab, Geff, job["k"], job["cap_regime"])
    mat_file = os.path.join(INSTANCE_DIR,
        f"mat_plain_{job['variable']}_s{job['split']}_d{job['d']}_G{Geff}_{job['cap_regime']}_k{job['k']}.mat")
    gs.write_matroid_file(mat_file, lab, caps)
    exact = ms.run_solver(EXE, d["inst_path"], "matroid", None, G_PLAIN, GROUPING_PLAIN,
                           not args.raw, args.time_limit, matroid_file=mat_file)
    S = exact["selected"]
    exact_rmse = it.temporal_group_rmse(d["Xtr_c"], d["Xte_c"], S, d["whole"], args.ridge)[0]
    S_g = ms.greedy_matroid(d["feats_p"], d["dims_p"], d["inst"], not args.raw, lab, caps)
    greedy_obj = ms.fair_value(d["feats_p"], d["dims_p"], d["inst"], not args.raw, S_g)
    greedy_rmse = it.temporal_group_rmse(d["Xtr_c"], d["Xte_c"], S_g, d["whole"], args.ridge)[0]
    rng = np.random.default_rng(20260701 + job["split"] * 97 + job["d"] + Geff)
    rand_rmses = []
    for _ in range(args.random_draws):
        S_r = rm.random_matroid(lab, caps, rng)
        rand_rmses.append(it.temporal_group_rmse(d["Xtr_c"], d["Xte_c"], S_r, d["whole"], args.ridge)[0])
    random_rmse = float(np.mean(rand_rmses))
    row = dict(variable=job["variable"], constraint="matroid", objective="plain", split=job["split"],
               d=job["d"], G=Geff, cap_regime=job["cap_regime"], k=job["k"], budget_frac="",
               p=d["inst"]["p"], exact_status=exact["status"], exact_objective=exact["maxmin"],
               exact_opt_gap_pct=exact["opt_gap_pct"], exact_nodes=exact["nodes"], exact_time=exact["time"],
               gap_is_lower_bound=exact["status"] != "Optimal",
               exact_metric=exact_rmse, greedy_metric=greedy_rmse, random_metric=random_rmse,
               greedy_gap_pct=ms.gap_pct(exact["maxmin"], greedy_obj),
               greedy_gain_pct=gain_pct(greedy_rmse, exact_rmse),
               random_gain_pct=gain_pct(random_rmse, exact_rmse))
    append_row(out_path, row)
    return row


def run_plain_knapsack(job, args, out_path):
    d = get_instance_data(job["variable"], job["split"], job["d"], args.splits,
                           args.train_frac, args.test_frac, args.cost_scale)
    exact = ms.run_solver(EXE, d["inst_path"], "knap", job["budget_frac"], G_PLAIN, GROUPING_PLAIN,
                           not args.raw, args.time_limit)
    S = exact["selected"]
    budget = job["budget_frac"] * d["inst"]["cost"].sum()
    exact_rmse = it.temporal_group_rmse(d["Xtr_c"], d["Xte_c"], S, d["whole"], args.ridge)[0]
    gains = {}
    metrics = {}
    for mode in ("basic", "ratio"):
        S_g = ms.greedy_knap(d["feats_p"], d["dims_p"], d["inst"], not args.raw, budget, mode)
        obj = ms.fair_value(d["feats_p"], d["dims_p"], d["inst"], not args.raw, S_g)
        rmse = it.temporal_group_rmse(d["Xtr_c"], d["Xte_c"], S_g, d["whole"], args.ridge)[0]
        metrics[mode] = (obj, rmse)
    rng = np.random.default_rng(20260701 + job["split"] * 97 + job["d"])
    rand_rmses = []
    for _ in range(args.random_draws):
        order = rng.permutation(d["inst"]["p"])
        S_r, used = [], 0.0
        for j in order:
            c = d["inst"]["cost"][j]
            if used + c <= budget + 1e-12:
                S_r.append(int(j)); used += c
        rand_rmses.append(it.temporal_group_rmse(d["Xtr_c"], d["Xte_c"], S_r, d["whole"], args.ridge)[0])
    random_rmse = float(np.mean(rand_rmses))
    row = dict(variable=job["variable"], constraint="knapsack", objective="plain", split=job["split"],
               d=job["d"], G="", cap_regime="", k="", budget_frac=job["budget_frac"],
               p=d["inst"]["p"], exact_status=exact["status"], exact_objective=exact["maxmin"],
               exact_opt_gap_pct=exact["opt_gap_pct"], exact_nodes=exact["nodes"], exact_time=exact["time"],
               gap_is_lower_bound=exact["status"] != "Optimal",
               exact_metric=exact_rmse, greedy_metric=metrics["basic"][1], greedy_ratio_metric=metrics["ratio"][1],
               random_metric=random_rmse,
               greedy_gap_pct=ms.gap_pct(exact["maxmin"], metrics["basic"][0]),
               greedy_ratio_gap_pct=ms.gap_pct(exact["maxmin"], metrics["ratio"][0]),
               greedy_gain_pct=gain_pct(metrics["basic"][1], exact_rmse),
               greedy_ratio_gain_pct=gain_pct(metrics["ratio"][1], exact_rmse),
               random_gain_pct=gain_pct(random_rmse, exact_rmse))
    append_row(out_path, row)
    return row


def run_maximin_matroid(job, args, out_path):
    d = get_instance_data(job["variable"], job["split"], job["d"], args.splits,
                           args.train_frac, args.test_frac, args.cost_scale)
    feats, dims, members, lab, Geff = get_regions(d["inst_path"], d["inst"], job["G"])
    caps = rm.build_caps(lab, Geff, job["k"], job["cap_regime"])
    groups_file = os.path.join(INSTANCE_DIR, f"groups_{job['variable']}_s{job['split']}_d{job['d']}_G{Geff}.grp")
    gs.write_groups_file(groups_file, feats)   # always from the regions used below (never a stale file)
    mat_file = os.path.join(INSTANCE_DIR,
        f"mat_mm_{job['variable']}_s{job['split']}_d{job['d']}_G{Geff}_{job['cap_regime']}_k{job['k']}.mat")
    gs.write_matroid_file(mat_file, lab, caps)
    exact = ms.run_solver(EXE, d["inst_path"], "matroid", None, None, None, not args.raw, args.time_limit,
                           groups_file=groups_file, matroid_file=mat_file)
    S = exact["selected"]
    projectors = list(zip(["regions"] * Geff, members))
    exact_worst = max(it.temporal_group_rmse(d["Xtr_c"], d["Xte_c"], S, projectors, args.ridge))
    S_g = ms.greedy_matroid(feats, dims, d["inst"], not args.raw, lab, caps)
    greedy_obj = ms.fair_value(feats, dims, d["inst"], not args.raw, S_g)
    greedy_worst = max(it.temporal_group_rmse(d["Xtr_c"], d["Xte_c"], S_g, projectors, args.ridge))
    rng = np.random.default_rng(20260701 + job["split"] * 97 + job["d"] + Geff)
    rand_worsts = []
    for _ in range(args.random_draws):
        S_r = rm.random_matroid(lab, caps, rng)
        rand_worsts.append(max(it.temporal_group_rmse(d["Xtr_c"], d["Xte_c"], S_r, projectors, args.ridge)))
    random_worst = float(np.mean(rand_worsts))
    row = dict(variable=job["variable"], constraint="matroid", objective="maximin", split=job["split"],
               d=job["d"], G=Geff, cap_regime=job["cap_regime"], k=job["k"], budget_frac="",
               p=d["inst"]["p"], exact_status=exact["status"], exact_objective=exact["maxmin"],
               exact_opt_gap_pct=exact["opt_gap_pct"], exact_nodes=exact["nodes"], exact_time=exact["time"],
               gap_is_lower_bound=exact["status"] != "Optimal",
               exact_metric=exact_worst, greedy_metric=greedy_worst, random_metric=random_worst,
               greedy_gap_pct=ms.gap_pct(exact["maxmin"], greedy_obj),
               greedy_gain_pct=gain_pct(greedy_worst, exact_worst),
               random_gain_pct=gain_pct(random_worst, exact_worst))
    append_row(out_path, row)
    return row


def run_maximin_knapsack(job, args, out_path):
    d = get_instance_data(job["variable"], job["split"], job["d"], args.splits,
                           args.train_frac, args.test_frac, args.cost_scale)
    G = job["G"]
    feats, dims, members, lab, Geff = get_regions(d["inst_path"], d["inst"], G)
    groups_file = os.path.join(INSTANCE_DIR, f"groups_{job['variable']}_s{job['split']}_d{job['d']}_G{Geff}.grp")
    gs.write_groups_file(groups_file, feats)   # always from the regions used below (never a stale file)
    exact = ms.run_solver(EXE, d["inst_path"], "knap", job["budget_frac"], None, None, not args.raw,
                           args.time_limit, groups_file=groups_file)
    S = exact["selected"]
    budget = job["budget_frac"] * d["inst"]["cost"].sum()
    projectors = list(zip(["regions"] * Geff, members))
    exact_worst = max(it.temporal_group_rmse(d["Xtr_c"], d["Xte_c"], S, projectors, args.ridge))
    metrics = {}
    for mode in ("basic", "ratio"):
        S_g = ms.greedy_knap(feats, dims, d["inst"], not args.raw, budget, mode)
        obj = ms.fair_value(feats, dims, d["inst"], not args.raw, S_g)
        worst = max(it.temporal_group_rmse(d["Xtr_c"], d["Xte_c"], S_g, projectors, args.ridge))
        metrics[mode] = (obj, worst)
    rng = np.random.default_rng(20260701 + job["split"] * 97 + job["d"] + Geff)
    rand_worsts = []
    for _ in range(args.random_draws):
        order = rng.permutation(d["inst"]["p"])
        S_r, used = [], 0.0
        for j in order:
            c = d["inst"]["cost"][j]
            if used + c <= budget + 1e-12:
                S_r.append(int(j)); used += c
        rand_worsts.append(max(it.temporal_group_rmse(d["Xtr_c"], d["Xte_c"], S_r, projectors, args.ridge)))
    random_worst = float(np.mean(rand_worsts))
    row = dict(variable=job["variable"], constraint="knapsack", objective="maximin", split=job["split"],
               d=job["d"], G=Geff, cap_regime="", k="", budget_frac=job["budget_frac"],
               p=d["inst"]["p"], exact_status=exact["status"], exact_objective=exact["maxmin"],
               exact_opt_gap_pct=exact["opt_gap_pct"], exact_nodes=exact["nodes"], exact_time=exact["time"],
               gap_is_lower_bound=exact["status"] != "Optimal",
               exact_metric=exact_worst, greedy_metric=metrics["basic"][1], greedy_ratio_metric=metrics["ratio"][1],
               random_metric=random_worst,
               greedy_gap_pct=ms.gap_pct(exact["maxmin"], metrics["basic"][0]),
               greedy_ratio_gap_pct=ms.gap_pct(exact["maxmin"], metrics["ratio"][0]),
               greedy_gain_pct=gain_pct(metrics["basic"][1], exact_worst),
               greedy_ratio_gain_pct=gain_pct(metrics["ratio"][1], exact_worst),
               random_gain_pct=gain_pct(random_worst, exact_worst))
    append_row(out_path, row)
    return row


CELL_FUNCS = {
    ("plain", "matroid"): run_plain_matroid,
    ("plain", "knapsack"): run_plain_knapsack,
    ("maximin", "matroid"): run_maximin_matroid,
    ("maximin", "knapsack"): run_maximin_knapsack,
}


def build_jobs(args):
    jobs = []
    variables = ms.csv_strings(args.variables)
    splits = list(range(args.splits))
    ks = ms.csv_ints(args.card_ks)
    bfs = ms.csv_floats(args.budget_fracs)
    cap_regimes = ms.csv_strings(args.cap_regimes)
    for variable in variables:
        for split in splits:
            for objective in ("plain", "maximin"):
                for cap_regime in cap_regimes:
                    for k in ks:
                        jobs.append(dict(variable=variable, constraint="matroid", objective=objective,
                                          split=split, d=args.dim, G=args.groups, cap_regime=cap_regime, k=k))
                for bf in bfs:
                    # plain+knapsack has no region dependency (unlike maximin+knapsack,
                    # which needs G for its region-partitioned objective) -- omit G so its
                    # job key matches the "" it writes to the output row's G column.
                    job = dict(variable=variable, constraint="knapsack", objective=objective,
                               split=split, d=args.dim, budget_frac=bf)
                    if objective == "maximin":
                        job["G"] = args.groups
                    jobs.append(job)
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variables", default="temperature,humidity")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--dim", type=int, default=12)
    ap.add_argument("--groups", type=int, default=6)
    ap.add_argument("--train-frac", type=float, default=0.60)
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--card-ks", default="12,18,24,30,36")
    ap.add_argument("--budget-fracs", default="0.15,0.25,0.35")
    ap.add_argument("--cap-regimes", default="balanced,skewed")
    ap.add_argument("--random-draws", type=int, default=5)
    ap.add_argument("--time-limit", type=int, default=600)
    ap.add_argument("--ridge", type=float, default=1e-6)
    ap.add_argument("--cost-scale", type=float, default=1.0)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "intel_ridge.csv"))
    args = ap.parse_args()

    jobs = build_jobs(args)
    done = load_done(args.out)
    print(f"{len(jobs)} total jobs, {len(done)} already done in {args.out}", flush=True)

    n_run = n_skip = 0
    for job in jobs:
        key = job_key(job)
        if key in done:
            n_skip += 1
            continue
        fn = CELL_FUNCS[(job["objective"], job["constraint"])]
        row = fn(job, args, args.out)
        done.add(key)
        n_run += 1
        tag = f"k={job.get('k','')}" if job["constraint"] == "matroid" else f"bf={job.get('budget_frac','')}"
        print(f"[{n_run} new, {n_skip} skipped] {job['variable']} {job['constraint']} {job['objective']} "
              f"split={job['split']} {tag}: {row['exact_status']} gap={row['greedy_gap_pct']:.2f}% "
              f"gain={row['greedy_gain_pct']:.2f}%", flush=True)

    print(f"\nDone. {n_run} newly computed, {n_skip} skipped (already present). Output: {args.out}")


if __name__ == "__main__":
    main()
