"""California Housing, Gamma regression (paper appendix: California Gamma extension).

Same candidates, costs and clusters as run_california_ridge.py. Candidate weights come from a pilot Gamma GLM
with the canonical (inverse) link, whose Fisher weight is mu_i^2 (the log link would give constant weights);
the linear predictor is clipped away from zero before inverting. Resumable: rows already in --out are skipped and each new row is appended immediately, so the script can be
stopped and restarted.

Usage:  python run_california_gamma.py --time-limit 300 --out california_gamma.csv    (run_california_gamma.bat sets the grid)
"""
import argparse
import csv
import os
import sys

import numpy as np
import statsmodels.api as sm
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import maxmin_scaling as ms
import matroid_utils as rm
import california_utils as cg
import grouped_synth as gs

warnings.filterwarnings("ignore", message=".*InversePower link function does not respect.*")
# Under cap_regime="skewed" (all datasets in this project use this to stress-test extreme
# quota imbalance -- see grouped_synth.caps_skewed), one k-means cluster's cap is always
# just 1, regardless of k. Fitting an n=d (or n<d) Gamma GLM there makes statsmodels'
# internal dispersion/scale estimate divide by a zero df_resid -- verified this does NOT
# affect the fitted coefficients (res.params, all that glm_mu_gamma actually reads) which
# stay finite; only an ancillary standard-error statistic we never use is undefined.
warnings.filterwarnings("ignore", message=".*divide by zero encountered in scalar divide.*")
warnings.filterwarnings("ignore", message=".*invalid value encountered in scalar divide.*")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)   # experiments/
EXE = os.path.join(HERE, "fair_dopt.exe")
G_PLAIN, GROUPING_PLAIN = 1, "modes"
INSTANCE_DIR = os.path.join(HERE, "california_gamma_instances")
os.makedirs(INSTANCE_DIR, exist_ok=True)

ETA_FLOOR = 0.1     # floors the linear predictor 1/mu; keeps mu <= 10 (y's max is 5.0)
WEIGHT_FLOOR = 1e-3
GAMMA_FAMILY = sm.families.Gamma(link=sm.families.links.InversePower())

FIELDNAMES = [
    "constraint", "objective", "split", "d", "G", "cap_regime", "k", "budget_frac",
    "p", "pilot_size",
    "exact_status", "exact_objective", "exact_opt_gap_pct", "exact_nodes", "exact_time",
    "gap_is_lower_bound",
    "exact_metric", "greedy_metric", "greedy_ratio_metric", "random_metric",
    "exact_deviance", "greedy_deviance", "greedy_ratio_deviance", "random_deviance",
    "greedy_gap_pct", "greedy_ratio_gap_pct",
    "greedy_gain_pct", "greedy_ratio_gain_pct", "random_gain_pct",
]


def job_key(j):
    return tuple(str(x) for x in (
        j["constraint"], j["objective"], j.get("cap_regime", ""),
        j.get("k", ""), j.get("budget_frac", ""), j["split"]))


def load_done(out_path):
    done = set()
    if os.path.exists(out_path):
        import pandas as pd
        df = pd.read_csv(out_path, dtype=str, keep_default_na=False)
        for _, r in df.iterrows():
            done.add((r["constraint"], r["objective"], r["cap_regime"],
                       r["k"], r["budget_frac"], r["split"]))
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


# ------------------------------------------------------------------------- Gamma GLM
def pilot_theta0_gamma(A_pilot, y_pilot):
    res = sm.GLM(y_pilot, A_pilot, family=GAMMA_FAMILY).fit(maxiter=100)
    return res.params


def glm_mu_gamma(A, theta0):
    eta = np.clip(A @ theta0, ETA_FLOOR, None)
    return 1.0 / eta


def glm_sigma2_gamma(A_pool, theta0):
    mu = glm_mu_gamma(A_pool, theta0)
    w = np.clip(mu ** 2, WEIGHT_FLOOR, None)
    return 1.0 / w


def eval_gamma3(A_train, y_train, A_test, y_test, fallback_mean):
    if len(A_train) == 0:
        mu_pred = np.full(len(y_test), fallback_mean)
    else:
        try:
            res = sm.GLM(y_train, A_train, family=GAMMA_FAMILY).fit(maxiter=100)
            mu_pred = glm_mu_gamma(A_test, res.params)
        except Exception:
            mu_pred = np.full(len(y_test), float(np.mean(y_train)))
    rmse = float(np.sqrt(np.mean((mu_pred - y_test) ** 2)))
    ratio = np.clip(y_test / np.clip(mu_pred, 1e-6, None), 1e-6, None)
    dev = float(np.mean(2.0 * ((y_test - mu_pred) / np.clip(mu_pred, 1e-6, None) - np.log(ratio))))
    return rmse, dev


def add_plain_eval(row, prefix, A_pool, y_pool, X_test, y_test, S, fallback_mean):
    S = list(S)
    rmse, dev = eval_gamma3(A_pool[S], y_pool[S], X_test, y_test, fallback_mean)
    row[f"{prefix}_rmse"] = rmse
    row[f"{prefix}_deviance"] = dev


def add_group_eval(row, prefix, A_pool, y_pool, X_test, y_test, S, pool_groups, test_groups, fallback_mean):
    Sset = set(int(i) for i in S)
    rmses, devs = [], []
    for g in range(len(test_groups)):
        Sg = sorted(Sset.intersection(int(i) for i in pool_groups[g]))
        rmse, dev = eval_gamma3(A_pool[Sg], y_pool[Sg], X_test[test_groups[g]], y_test[test_groups[g]], fallback_mean)
        rmses.append(rmse); devs.append(dev)
    row[f"{prefix}_rmse"] = float(np.max(rmses))
    row[f"{prefix}_deviance"] = float(np.max(devs))


# ------------------------------------------------------------------- k-means grouping
def kmeans_regions(A, G):
    p = A.shape[0]
    X = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    centers = X[(np.arange(G) * p // G).astype(int)].copy()
    assign = np.zeros(p, dtype=int)
    for it in range(50):
        dist = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_assign = dist.argmin(axis=1)
        changed = np.any(new_assign != assign)
        assign = new_assign
        for g in range(G):
            members = np.where(assign == g)[0]
            if len(members) == 0:
                far = np.argmax(((X - centers[assign]) ** 2).sum(axis=1))
                centers[g] = X[far]
                assign[far] = g
            else:
                centers[g] = X[members].mean(axis=0)
        if not changed and it > 0:
            break
    members_list = [np.where(assign == g)[0] for g in range(G)]
    feats = [A @ A[m].T for m in members_list]
    dims = [len(m) for m in members_list]
    return members_list, feats, dims, centers


def assign_nearest(X_rows, centers):
    Xn = X_rows / (np.linalg.norm(X_rows, axis=1, keepdims=True) + 1e-12)
    dist = ((Xn[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    assign = dist.argmin(axis=1)
    return [np.where(assign == g)[0] for g in range(centers.shape[0])]


# ------------------------------------------------------------------ per-split cache
_cache = {}
_dataset_cache = None


def _dataset(args):
    global _dataset_cache
    if _dataset_cache is None:
        _dataset_cache = cg.load_california(args.data)
    return _dataset_cache


def get_data(split, args):
    if split in _cache:
        return _cache[split]
    X0, y, dens = _dataset(args)
    rng_master = np.random.default_rng(args.seed)
    rng = np.random.default_rng(int(rng_master.integers(0, 2**31 - 1)) + split)
    idx = rng.permutation(len(X0))
    n_train = int(round(args.train_frac * len(idx)))
    train_all = idx[:n_train]
    test_idx = idx[n_train:n_train + args.n_test]

    pilot_idx = rng.choice(train_all, size=min(args.pilot_size, len(train_all)), replace=False)
    pool_candidates = np.setdiff1d(train_all, pilot_idx)
    pool_idx = rng.choice(pool_candidates, size=args.p, replace=False)

    train_pos = {int(ix): pos for pos, ix in enumerate(train_all)}
    pool_pos = np.array([train_pos[int(ix)] for ix in pool_idx])
    pilot_pos = np.array([train_pos[int(ix)] for ix in pilot_idx])

    X_train_all, X_test = cg.standardize_train_test(X0[train_all, :6], X0[test_idx, :6])
    A_pool = X_train_all[pool_pos]
    A_pilot = X_train_all[pilot_pos]
    y_pool = y[pool_idx]
    y_pilot = y[pilot_idx]
    y_test = y[test_idx]

    theta0 = pilot_theta0_gamma(A_pilot, y_pilot)
    sigma2 = glm_sigma2_gamma(A_pool, theta0)

    cinv = 1.0 / dens[pool_idx]
    cost = cinv / cinv.mean() + args.cost_floor

    inst_name = f"california_gamma_split{split}_p{args.p}_d{A_pool.shape[1]}.txt"
    inst_path = os.path.join(INSTANCE_DIR, inst_name)
    cg.write_instance(inst_path, A_pool, cost, sigma2)
    inst = ms.read_instance(inst_path)
    feats_p, dims_p, _ = ms.build_groups(inst, G_PLAIN, GROUPING_PLAIN)

    pool_groups, feats, dims, centers = kmeans_regions(inst["A"], args.groups)
    G = len(dims)
    lab = rm.labels_from_partition(inst["p"], pool_groups)
    test_groups = assign_nearest(X_test, centers)
    if any(len(g) == 0 for g in pool_groups) or any(len(g) == 0 for g in test_groups):
        raise ValueError(f"split={split}: empty k-means cluster; pick a different seed/p/groups")
    print(f"[california-gamma] split={split}: kmeans(G={G}) pool sizes={[len(m) for m in pool_groups]} "
          f"test sizes={[len(t) for t in test_groups]}, sigma2 range=[{sigma2.min():.3g},{sigma2.max():.3g}]",
          flush=True)

    groups_file = os.path.join(INSTANCE_DIR, f"groups_california_gamma_split{split}_G{G}.grp")
    gs.write_groups_file(groups_file, feats)

    whole_test = [np.arange(len(test_idx))]

    result = dict(inst_path=inst_path, inst=inst, A_pool=A_pool, y_pool=y_pool,
                  X_test=X_test, y_test=y_test, test_groups=test_groups,
                  pool_groups=pool_groups, groups_file=groups_file, feats=feats, dims=dims,
                  G=G, lab=lab, feats_p=feats_p, dims_p=dims_p, whole_test=whole_test,
                  pilot_size=len(pilot_idx), fallback_mean=float(y_pool.mean()))
    _cache[split] = result
    return result


# ------------------------------------------------------------------------- 4 cells
def run_plain_matroid(job, args, out_path):
    d = get_data(job["split"], args)
    caps = rm.build_caps(d["lab"], d["G"], job["k"], job["cap_regime"])
    mat_file = os.path.join(INSTANCE_DIR, f"mat_plain_s{job['split']}_G{d['G']}_{job['cap_regime']}_k{job['k']}.mat")
    gs.write_matroid_file(mat_file, d["lab"], caps)
    exact = ms.run_solver(EXE, d["inst_path"], "matroid", None, G_PLAIN, GROUPING_PLAIN,
                           not args.raw, args.time_limit, matroid_file=mat_file)
    S = exact["selected"]
    tmp = {}
    add_plain_eval(tmp, "exact", d["A_pool"], d["y_pool"], d["X_test"], d["y_test"], S, d["fallback_mean"])
    S_g = ms.greedy_matroid(d["feats_p"], d["dims_p"], d["inst"], not args.raw, d["lab"], caps)
    greedy_obj = ms.fair_value(d["feats_p"], d["dims_p"], d["inst"], not args.raw, S_g)
    add_plain_eval(tmp, "greedy", d["A_pool"], d["y_pool"], d["X_test"], d["y_test"], S_g, d["fallback_mean"])
    rng = np.random.default_rng(20260701 + job["split"] * 97 + d["G"])
    rand_rmses, rand_devs = [], []
    for _ in range(args.random_draws):
        S_r = rm.random_matroid(d["lab"], caps, rng)
        add_plain_eval(tmp, "rand", d["A_pool"], d["y_pool"], d["X_test"], d["y_test"], S_r, d["fallback_mean"])
        rand_rmses.append(tmp["rand_rmse"]); rand_devs.append(tmp["rand_deviance"])
    row = dict(constraint="matroid", objective="plain", split=job["split"],
               d=d["inst"]["d"], G=d["G"], cap_regime=job["cap_regime"], k=job["k"], budget_frac="",
               p=d["inst"]["p"], pilot_size=d["pilot_size"],
               exact_status=exact["status"], exact_objective=exact["maxmin"],
               exact_opt_gap_pct=exact["opt_gap_pct"], exact_nodes=exact["nodes"], exact_time=exact["time"],
               gap_is_lower_bound=exact["status"] != "Optimal",
               exact_metric=tmp["exact_rmse"], greedy_metric=tmp["greedy_rmse"], random_metric=float(np.mean(rand_rmses)),
               exact_deviance=tmp["exact_deviance"], greedy_deviance=tmp["greedy_deviance"], random_deviance=float(np.mean(rand_devs)),
               greedy_gap_pct=ms.gap_pct(exact["maxmin"], greedy_obj),
               greedy_gain_pct=gain_pct(tmp["greedy_rmse"], tmp["exact_rmse"]),
               random_gain_pct=gain_pct(float(np.mean(rand_rmses)), tmp["exact_rmse"]))
    append_row(out_path, row)
    return row


def run_plain_knapsack(job, args, out_path):
    d = get_data(job["split"], args)
    exact = ms.run_solver(EXE, d["inst_path"], "knap", job["budget_frac"], G_PLAIN, GROUPING_PLAIN,
                           not args.raw, args.time_limit)
    S = exact["selected"]
    budget = job["budget_frac"] * d["inst"]["cost"].sum()
    tmp = {}
    add_plain_eval(tmp, "exact", d["A_pool"], d["y_pool"], d["X_test"], d["y_test"], S, d["fallback_mean"])
    metrics = {}
    for mode in ("basic", "ratio"):
        S_g = ms.greedy_knap(d["feats_p"], d["dims_p"], d["inst"], not args.raw, budget, mode)
        obj = ms.fair_value(d["feats_p"], d["dims_p"], d["inst"], not args.raw, S_g)
        add_plain_eval(tmp, f"g_{mode}", d["A_pool"], d["y_pool"], d["X_test"], d["y_test"], S_g, d["fallback_mean"])
        metrics[mode] = obj
    rng = np.random.default_rng(20260701 + job["split"] * 97)
    rand_rmses, rand_devs = [], []
    for _ in range(args.random_draws):
        order = rng.permutation(d["inst"]["p"])
        S_r, used = [], 0.0
        for j in order:
            c = d["inst"]["cost"][j]
            if used + c <= budget + 1e-12:
                S_r.append(int(j)); used += c
        add_plain_eval(tmp, "rand", d["A_pool"], d["y_pool"], d["X_test"], d["y_test"], S_r, d["fallback_mean"])
        rand_rmses.append(tmp["rand_rmse"]); rand_devs.append(tmp["rand_deviance"])
    row = dict(constraint="knapsack", objective="plain", split=job["split"],
               d=d["inst"]["d"], G="", cap_regime="", k="", budget_frac=job["budget_frac"],
               p=d["inst"]["p"], pilot_size=d["pilot_size"],
               exact_status=exact["status"], exact_objective=exact["maxmin"],
               exact_opt_gap_pct=exact["opt_gap_pct"], exact_nodes=exact["nodes"], exact_time=exact["time"],
               gap_is_lower_bound=exact["status"] != "Optimal",
               exact_metric=tmp["exact_rmse"], greedy_metric=tmp["g_basic_rmse"], greedy_ratio_metric=tmp["g_ratio_rmse"],
               random_metric=float(np.mean(rand_rmses)),
               exact_deviance=tmp["exact_deviance"], greedy_deviance=tmp["g_basic_deviance"],
               greedy_ratio_deviance=tmp["g_ratio_deviance"], random_deviance=float(np.mean(rand_devs)),
               greedy_gap_pct=ms.gap_pct(exact["maxmin"], metrics["basic"]),
               greedy_ratio_gap_pct=ms.gap_pct(exact["maxmin"], metrics["ratio"]),
               greedy_gain_pct=gain_pct(tmp["g_basic_rmse"], tmp["exact_rmse"]),
               greedy_ratio_gain_pct=gain_pct(tmp["g_ratio_rmse"], tmp["exact_rmse"]),
               random_gain_pct=gain_pct(float(np.mean(rand_rmses)), tmp["exact_rmse"]))
    append_row(out_path, row)
    return row


def run_maximin_matroid(job, args, out_path):
    d = get_data(job["split"], args)
    caps = rm.build_caps(d["lab"], d["G"], job["k"], job["cap_regime"])
    mat_file = os.path.join(INSTANCE_DIR, f"mat_mm_s{job['split']}_G{d['G']}_{job['cap_regime']}_k{job['k']}.mat")
    gs.write_matroid_file(mat_file, d["lab"], caps)
    exact = ms.run_solver(EXE, d["inst_path"], "matroid", None, None, None, not args.raw, args.time_limit,
                           groups_file=d["groups_file"], matroid_file=mat_file)
    S = exact["selected"]
    tmp = {}
    add_group_eval(tmp, "exact", d["A_pool"], d["y_pool"], d["X_test"], d["y_test"], S,
                    d["pool_groups"], d["test_groups"], d["fallback_mean"])
    S_g = ms.greedy_matroid(d["feats"], d["dims"], d["inst"], not args.raw, d["lab"], caps)
    greedy_obj = ms.fair_value(d["feats"], d["dims"], d["inst"], not args.raw, S_g)
    add_group_eval(tmp, "greedy", d["A_pool"], d["y_pool"], d["X_test"], d["y_test"], S_g,
                    d["pool_groups"], d["test_groups"], d["fallback_mean"])
    rng = np.random.default_rng(20260701 + job["split"] * 97 + d["G"])
    rand_rmses, rand_devs = [], []
    for _ in range(args.random_draws):
        S_r = rm.random_matroid(d["lab"], caps, rng)
        add_group_eval(tmp, "rand", d["A_pool"], d["y_pool"], d["X_test"], d["y_test"], S_r,
                        d["pool_groups"], d["test_groups"], d["fallback_mean"])
        rand_rmses.append(tmp["rand_rmse"]); rand_devs.append(tmp["rand_deviance"])
    row = dict(constraint="matroid", objective="maximin", split=job["split"],
               d=d["inst"]["d"], G=d["G"], cap_regime=job["cap_regime"], k=job["k"], budget_frac="",
               p=d["inst"]["p"], pilot_size=d["pilot_size"],
               exact_status=exact["status"], exact_objective=exact["maxmin"],
               exact_opt_gap_pct=exact["opt_gap_pct"], exact_nodes=exact["nodes"], exact_time=exact["time"],
               gap_is_lower_bound=exact["status"] != "Optimal",
               exact_metric=tmp["exact_rmse"], greedy_metric=tmp["greedy_rmse"], random_metric=float(np.mean(rand_rmses)),
               exact_deviance=tmp["exact_deviance"], greedy_deviance=tmp["greedy_deviance"], random_deviance=float(np.mean(rand_devs)),
               greedy_gap_pct=ms.gap_pct(exact["maxmin"], greedy_obj),
               greedy_gain_pct=gain_pct(tmp["greedy_rmse"], tmp["exact_rmse"]),
               random_gain_pct=gain_pct(float(np.mean(rand_rmses)), tmp["exact_rmse"]))
    append_row(out_path, row)
    return row


def run_maximin_knapsack(job, args, out_path):
    d = get_data(job["split"], args)
    exact = cg.run_solver_groups_file(EXE, d["inst_path"], d["groups_file"], "knap", job["budget_frac"],
                                       not args.raw, args.time_limit)
    S = exact["selected"]
    budget = job["budget_frac"] * d["inst"]["cost"].sum()
    tmp = {}
    add_group_eval(tmp, "exact", d["A_pool"], d["y_pool"], d["X_test"], d["y_test"], S,
                    d["pool_groups"], d["test_groups"], d["fallback_mean"])
    metrics = {}
    for mode in ("basic", "ratio"):
        S_g = ms.greedy_knap(d["feats"], d["dims"], d["inst"], not args.raw, budget, mode)
        obj = ms.fair_value(d["feats"], d["dims"], d["inst"], not args.raw, S_g)
        add_group_eval(tmp, f"g_{mode}", d["A_pool"], d["y_pool"], d["X_test"], d["y_test"], S_g,
                        d["pool_groups"], d["test_groups"], d["fallback_mean"])
        metrics[mode] = obj
    rng = np.random.default_rng(20260701 + job["split"] * 97 + d["G"])
    rand_rmses, rand_devs = [], []
    for _ in range(args.random_draws):
        order = rng.permutation(d["inst"]["p"])
        S_r, used = [], 0.0
        for j in order:
            c = d["inst"]["cost"][j]
            if used + c <= budget + 1e-12:
                S_r.append(int(j)); used += c
        add_group_eval(tmp, "rand", d["A_pool"], d["y_pool"], d["X_test"], d["y_test"], S_r,
                        d["pool_groups"], d["test_groups"], d["fallback_mean"])
        rand_rmses.append(tmp["rand_rmse"]); rand_devs.append(tmp["rand_deviance"])
    row = dict(constraint="knapsack", objective="maximin", split=job["split"],
               d=d["inst"]["d"], G=d["G"], cap_regime="", k="", budget_frac=job["budget_frac"],
               p=d["inst"]["p"], pilot_size=d["pilot_size"],
               exact_status=exact["status"], exact_objective=exact["maxmin"],
               exact_opt_gap_pct=exact["opt_gap_pct"], exact_nodes=exact["nodes"], exact_time=exact["time"],
               gap_is_lower_bound=exact["status"] != "Optimal",
               exact_metric=tmp["exact_rmse"], greedy_metric=tmp["g_basic_rmse"], greedy_ratio_metric=tmp["g_ratio_rmse"],
               random_metric=float(np.mean(rand_rmses)),
               exact_deviance=tmp["exact_deviance"], greedy_deviance=tmp["g_basic_deviance"],
               greedy_ratio_deviance=tmp["g_ratio_deviance"], random_deviance=float(np.mean(rand_devs)),
               greedy_gap_pct=ms.gap_pct(exact["maxmin"], metrics["basic"]),
               greedy_ratio_gap_pct=ms.gap_pct(exact["maxmin"], metrics["ratio"]),
               greedy_gain_pct=gain_pct(tmp["g_basic_rmse"], tmp["exact_rmse"]),
               greedy_ratio_gain_pct=gain_pct(tmp["g_ratio_rmse"], tmp["exact_rmse"]),
               random_gain_pct=gain_pct(float(np.mean(rand_rmses)), tmp["exact_rmse"]))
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
    splits = list(range(args.splits))
    ks = ms.csv_ints(args.card_ks)
    bfs = ms.csv_floats(args.budget_fracs)
    cap_regimes = ms.csv_strings(args.cap_regimes)
    for split in splits:
        for objective in ("plain", "maximin"):
            for cap_regime in cap_regimes:
                for k in ks:
                    jobs.append(dict(constraint="matroid", objective=objective,
                                      split=split, cap_regime=cap_regime, k=k))
            for bf in bfs:
                jobs.append(dict(constraint="knapsack", objective=objective,
                                  split=split, budget_frac=bf))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "downstream", "data", "california.npz"))
    ap.add_argument("--groups", type=int, default=2, help="number of k-means clusters (G)")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20260701)
    ap.add_argument("--p", type=int, default=40)
    ap.add_argument("--pilot-size", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--card-ks", default="16,20,24,28,32")
    ap.add_argument("--budget-fracs", default="0.15,0.25,0.35")
    ap.add_argument("--cap-regimes", default="balanced,skewed")
    ap.add_argument("--random-draws", type=int, default=5)
    ap.add_argument("--time-limit", type=int, default=300)
    ap.add_argument("--cost-floor", type=float, default=0.1)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "california_gamma.csv"))
    args = ap.parse_args()

    if not os.path.exists(EXE):
        raise FileNotFoundError(f"missing {EXE}; build dopt_fair first")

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
        print(f"[{n_run} new, {n_skip} skipped] {job['constraint']} {job['objective']} "
              f"split={job['split']} {tag}: {row['exact_status']} gap={row['greedy_gap_pct']:.2f}% "
              f"gain={row['greedy_gain_pct']:.2f}%", flush=True)

    print(f"\nDone. {n_run} newly computed, {n_skip} skipped (already present). Output: {args.out}")


if __name__ == "__main__":
    main()
