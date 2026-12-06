"""Scaling sweeps for max-min D-optimal design.

Runs both cardinality and knapsack versions of fair_dopt.exe across existing
D-optimal-design instances, then evaluates greedy baselines on the same max-min
objective.  In knapsack mode we report both:

  * basic greedy: largest raw max-min improvement among feasible items
  * ratio greedy: largest improvement per unit cost among feasible items

The C++ solver already reports a ratio-greedy baseline, but this script
recomputes both baselines in one place so the card/knap tables are comparable.
"""
import argparse
import csv
import glob
import hashlib
import math
import os
import re
import subprocess
from collections import defaultdict

import numpy as np


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
INST_ROOT = os.path.join(ROOT, "dopt", "instances")


def csv_ints(text):
    return [int(x) for x in text.split(",") if x.strip()]


def csv_floats(text):
    return [float(x) for x in text.split(",") if x.strip()]


def csv_strings(text):
    return [x.strip() for x in text.split(",") if x.strip()]


def read_instance(path):
    lines = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if text and not text.startswith("#"):
                lines.append(text)
    p, d = [int(x) for x in lines[0].split()[:2]]
    eps = float(lines[1].split()[0])
    cost = np.zeros(p)
    sigma2 = np.ones(p)
    A = np.zeros((p, d))
    for i in range(p):
        parts = [float(x) for x in lines[2 + i].split()]
        cost[i], sigma2[i] = parts[0], parts[1]
        A[i] = parts[2:2 + d]
    return {"p": p, "d": d, "eps": eps, "cost": cost, "sigma2": sigma2, "A": A}


def build_groups(inst, G, grouping):
    A = inst["A"]
    p, d = A.shape
    if grouping == "modes":
        base, rem, start = d // G, d % G, 0
        feats = []
        dims = []
        projectors = []
        for g in range(G):
            sz = base + (1 if g < rem else 0)
            coords = np.arange(start, start + sz)
            feats.append(A[:, coords].copy())
            dims.append(sz)
            projectors.append(("modes", coords))
            start += sz
        return feats, dims, projectors
    if grouping != "regions":
        raise ValueError(f"unknown grouping: {grouping}")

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

    feats = []
    dims = []
    projectors = []
    for g in range(G):
        members = np.where(assign == g)[0]
        dims.append(len(members))
        feats.append(A @ A[members].T)
        projectors.append(("regions", members))
    return feats, dims, projectors


def make_test_A(inst, n_test, jitter, seed):
    """Held-out feature rows from an empirical pool distribution."""
    rng = np.random.default_rng(seed)
    A = inst["A"]
    idx = rng.choice(A.shape[0], size=n_test, replace=True)
    sd = A.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return A[idx] + jitter * rng.standard_normal((n_test, A.shape[1])) * sd


def project_test_groups(A_train, A_test, projectors):
    out = []
    for kind, payload in projectors:
        if kind == "modes":
            out.append(A_test[:, payload])
        else:
            out.append(A_test @ A_train[payload].T)
    return out


def logdet_group(feat, sigma2, eps, S):
    n = feat.shape[1] if feat.ndim == 2 else 0
    if n == 0:
        return -math.inf
    M = eps * np.eye(n)
    for j in S:
        v = feat[j]
        M += np.outer(v, v) / sigma2[j]
    sign, val = np.linalg.slogdet(M)
    return float(val) if sign > 0 else -math.inf


def fair_value(feats, dims, inst, normalized, S):
    weights = [1.0 / dg if normalized else 1.0 for dg in dims]
    vals = []
    for g, feat in enumerate(feats):
        vals.append(weights[g] * logdet_group(feat, inst["sigma2"], inst["eps"], S))
    return min(vals)


def stable_seed(*parts):
    text = "|".join(str(x) for x in parts)
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


def group_downstream_rmse(feats, test_feats, inst, S, reps, noise_sd, seed):
    """Monte Carlo downstream RMSE for each maxmin group.

    For group g, use its local pool features feat[g] as a linear sensing model
    y_i = a_i^(g)^T theta_g + noise.  A method selects global sensors S; we
    fit ridge on S and test on a held-out feature set for that group.  The
    per-group RMSEs are averaged over shared theta/noise draws, making method
    comparisons paired within an instance/regime/budget.
    """
    S = list(S)
    rng = np.random.default_rng(seed)
    out = []
    for feat, Xte in zip(feats, test_feats):
        p, dg = feat.shape
        vals = []
        Xs = feat[S]
        s2 = inst["sigma2"][S] if S else np.asarray([], float)
        for _ in range(reps):
            theta = rng.standard_normal(dg)
            y_true = feat @ theta
            y_test = Xte @ theta
            if S:
                y_sel = y_true[S] + noise_sd * rng.standard_normal(len(S))
                M = inst["eps"] * np.eye(dg) + (Xs.T * (1.0 / s2)) @ Xs
                b = (Xs.T * (1.0 / s2)) @ y_sel
                beta = np.linalg.solve(M, b)
            else:
                beta = np.zeros(dg)
            vals.append(float(np.sqrt(np.mean((Xte @ beta - y_test) ** 2))))
        out.append(float(np.mean(vals)))
    return out


def add_rmse_fields(row, prefix, feats, test_feats, inst, S, reps, noise_sd, seed):
    vals = group_downstream_rmse(feats, test_feats, inst, S, reps, noise_sd, seed)
    row[f"{prefix}_group_rmse"] = ";".join(f"{x:.6g}" for x in vals)
    for g, val in enumerate(vals):
        row[f"{prefix}_group{g}_rmse"] = val
    row[f"{prefix}_mean_group_rmse"] = float(np.mean(vals))
    row[f"{prefix}_worst_group_rmse"] = float(np.max(vals))


def global_downstream_rmse(inst, test_A, S, reps, noise_sd, seed):
    """Overall RMSE of ONE global model y = a^T theta (full d features) fit on S, over the
    held-out test set test_A. Reported for every variant alongside the per-group RMSE."""
    S = list(S)
    rng = np.random.default_rng(seed)
    A = inst["A"]
    d = inst["d"]
    Xs = A[S]
    s2 = inst["sigma2"][S] if S else np.asarray([], float)
    vals = []
    for _ in range(reps):
        theta = rng.standard_normal(d)
        y_test = test_A @ theta
        if S:
            y_sel = (Xs @ theta) + noise_sd * rng.standard_normal(len(S))
            M = inst["eps"] * np.eye(d) + (Xs.T * (1.0 / s2)) @ Xs
            beta = np.linalg.solve(M, (Xs.T * (1.0 / s2)) @ y_sel)
        else:
            beta = np.zeros(d)
        vals.append(float(np.sqrt(np.mean((test_A @ beta - y_test) ** 2))))
    return float(np.mean(vals))


def add_global_rmse_field(row, prefix, inst, test_A, S, reps, noise_sd, seed):
    row[f"{prefix}_global_rmse"] = global_downstream_rmse(inst, test_A, S, reps, noise_sd, seed)


def greedy_card(feats, dims, inst, normalized, k):
    S = []
    taken = np.zeros(inst["p"], dtype=bool)
    for _ in range(min(k, inst["p"])):
        best, best_val = -1, -math.inf
        for j in range(inst["p"]):
            if taken[j]:
                continue
            val = fair_value(feats, dims, inst, normalized, S + [j])
            if val > best_val:
                best, best_val = j, val
        if best < 0:
            break
        S.append(best)
        taken[best] = True
    return sorted(S)


def greedy_knap(feats, dims, inst, normalized, budget, mode):
    S = []
    used = 0.0
    taken = np.zeros(inst["p"], dtype=bool)
    cur = fair_value(feats, dims, inst, normalized, S)
    while True:
        best, best_score, best_impr = -1, 0.0, 0.0
        for j in range(inst["p"]):
            if taken[j] or inst["cost"][j] > budget - used + 1e-12:
                continue
            val = fair_value(feats, dims, inst, normalized, S + [j])
            impr = val - cur
            if impr <= 1e-12:
                continue
            score = impr if mode == "basic" else impr / max(inst["cost"][j], 1e-12)
            if score > best_score:
                best, best_score, best_impr = j, score, impr
        if best < 0:
            break
        S.append(best)
        taken[best] = True
        used += inst["cost"][best]
        cur += best_impr
    return sorted(S)


def greedy_matroid(feats, dims, inst, normalized, m_group, m_cap):
    """Matroid greedy: add the feasible (cap-respecting) candidate that most improves the
    max-min value. Guarantees only 1/2 of optimum under a matroid (vs 1-1/e for cardinality)."""
    S = []
    taken = np.zeros(inst["p"], dtype=bool)
    rem = list(m_cap)
    while True:
        best, best_val = -1, -math.inf
        for j in range(inst["p"]):
            if taken[j] or rem[m_group[j]] <= 0:
                continue
            val = fair_value(feats, dims, inst, normalized, S + [j])
            if val > best_val:
                best, best_val = j, val
        if best < 0:
            break
        S.append(best)
        taken[best] = True
        rem[m_group[best]] -= 1
    return sorted(S)


def parse_field(text, key, default=""):
    m = re.search(rf"(^|\s){re.escape(key)}=([^\s]+)", text)
    return m.group(2) if m else default


def parse_selected(text):
    m = re.search(r"selected=\{([^}]*)\}\s+size=(\d+)", text)
    if not m:
        return [], ""
    idx = [int(x) for x in m.group(1).split(",") if x.strip()]
    return sorted(idx), m.group(2)


def instance_family(path):
    return os.path.basename(path).split("_", 1)[0]


def instance_size_key(path):
    m = re.search(r"_p(\d+)_d(\d+)_s(\d+)", os.path.basename(path))
    return tuple(int(x) for x in m.groups()) if m else (0, 0, 0)


def describe_instance(path, inst):
    name = os.path.basename(path)
    fam = instance_family(path)
    p, d = inst["p"], inst["d"]
    m = re.search(r"_s(\d+)", name)
    seed = m.group(1) if m else ""

    rank = re.match(r"lowrankr(\d+)$", fam)
    if rank:
        return {
            "data_source": "synthetic",
            "instance_type": "lowrank_rank_spectrum",
            "instance_label": f"synthetic low-rank rank={rank.group(1)}, p={p}, d={d}, seed={seed}",
        }
    if fam in {"iid", "lowrank", "spatial"}:
        return {
            "data_source": "synthetic",
            "instance_type": fam,
            "instance_label": f"synthetic {fam}, p={p}, d={d}, seed={seed}",
        }
    if fam == "intel":
        variable = "humidity" if "humidity" in name else "temperature" if "temp" in name else "unknown"
        return {
            "data_source": "Intel Berkeley Lab",
            "instance_type": "full_data_pod",
            "instance_label": f"Intel Berkeley {variable}, full-data POD instance, p={p}, d={d}",
        }
    return {
        "data_source": fam,
        "instance_type": fam,
        "instance_label": f"{fam} instance {name}, p={p}, d={d}",
    }


def default_instances(profile, families, seeds):
    if profile == "mod":
        roots = [os.path.join(INST_ROOT, "mod")]
        patterns = ["*.txt"]
    elif profile == "full":
        roots = [
            os.path.join(INST_ROOT, "small"),
            os.path.join(INST_ROOT, "medium"),
            os.path.join(INST_ROOT, "large"),
        ]
        patterns = ["*.txt"]
    else:
        roots = [os.path.join(INST_ROOT, "small"), os.path.join(INST_ROOT, "medium")]
        patterns = ["*.txt"]

    out = []
    fams = set(families)
    seed_set = set(seeds)
    for root in roots:
        for pat in patterns:
            for path in glob.glob(os.path.join(root, pat)):
                fam = instance_family(path)
                p, d, s = instance_size_key(path)
                if fam not in fams or s not in seed_set:
                    continue
                if profile == "default" and p > 40:
                    continue
                out.append(path)
    return sorted(out, key=lambda x: (instance_size_key(x), os.path.basename(x)))


def run_solver(exe, inst_path, regime, value, G, grouping, normalized, time_limit,
               groups_file=None, matroid_file=None):
    args = [exe, inst_path]
    if regime == "card":
        args += ["--card", str(int(value))]
    elif regime == "matroid":                       # partition-matroid constraint
        args += ["--matroid", matroid_file]
    else:                                           # knapsack
        args += ["--budget-frac", str(float(value))]
    if groups_file:                                 # external objective groups (candidate partition)
        args += ["--groups-file", groups_file]
    else:
        args += ["--groups", str(G), "--grouping", grouping]
    args += ["--time-limit", str(time_limit)]
    if normalized:
        args.append("--normalized")
    r = subprocess.run(args, capture_output=True, text=True, timeout=max(time_limit + 30, 60))
    text = (r.stdout or "") + "\n" + (r.stderr or "")
    if r.returncode != 0:
        raise RuntimeError(text.strip())
    selected, size = parse_selected(text)
    return {
        "stdout": text,
        "status": parse_field(text, "status", "NA"),
        "maxmin": float(parse_field(text, "maxmin", "nan")),
        "maxmin_efficiency": parse_field(text, "maxmin_efficiency", ""),
        "opt_gap_pct": parse_field(text, "opt_gap_percent", ""),
        "nodes": parse_field(text, "nodes", ""),
        "time": parse_field(text, "solve_time_seconds", ""),
        "selected": selected,
        "size": size,
        "total_weight": parse_field(text, "total_weight", ""),
    }


def gap_pct(exact, approx):
    if not np.isfinite(exact) or not np.isfinite(approx) or abs(exact) <= 1e-12:
        return np.nan
    return max(0.0, (exact - approx) / abs(exact) * 100.0)


def add_baseline(row, prefix, feats, test_feats, dims, inst, normalized, S, args, rmse_seed):
    val = fair_value(feats, dims, inst, normalized, S)
    row[f"{prefix}_maxmin"] = val
    row[f"{prefix}_size"] = len(S)
    row[f"{prefix}_cost"] = float(inst["cost"][S].sum()) if S else 0.0
    row[f"{prefix}_gap_pct"] = gap_pct(row["exact_maxmin"], val)
    add_rmse_fields(row, prefix, feats, test_feats, inst, S, args.rmse_reps, args.noise_sd, rmse_seed)


def run_case(rows, exe, inst_path, regime, value, G, grouping, normalized, args):
    inst = read_instance(inst_path)
    if grouping == "modes" and G > inst["d"]:
        return
    if grouping == "regions" and G > inst["p"]:
        return
    feats, dims, projectors = build_groups(inst, G, grouping)
    test_A = make_test_A(inst, args.n_test, args.test_jitter, stable_seed(os.path.basename(inst_path), G, grouping, args.rmse_seed, "test"))
    test_feats = project_test_groups(inst["A"], test_A, projectors)
    exact = run_solver(exe, inst_path, regime, value, G, grouping, normalized, args.time_limit)
    S_exact = exact["selected"]
    rmse_seed = stable_seed(os.path.basename(inst_path), regime, value, G, grouping, args.rmse_seed)
    row = {
        "instance": os.path.basename(inst_path),
        "family": instance_family(inst_path),
        **describe_instance(inst_path, inst),
        "p": inst["p"],
        "d": inst["d"],
        "regime": regime,
        "grouping": grouping,
        "G": G,
        "group_dims": ",".join(str(x) for x in dims),
        "normalized": normalized,
        "k": int(value) if regime == "card" else "",
        "budget_frac": float(value) if regime == "knap" else "",
        "budget": float(value * inst["cost"].sum()) if regime == "knap" else "",
        "exact_status": exact["status"],
        "exact_maxmin": exact["maxmin"],
        "exact_efficiency": exact["maxmin_efficiency"],
        "exact_size": len(S_exact),
        "exact_cost": float(inst["cost"][S_exact].sum()) if S_exact else 0.0,
        "exact_opt_gap_pct": exact["opt_gap_pct"],
        "exact_nodes": exact["nodes"],
        "exact_time": exact["time"],
        "gap_is_lower_bound": exact["status"] != "Optimal",
    }
    add_rmse_fields(row, "exact", feats, test_feats, inst, S_exact, args.rmse_reps, args.noise_sd, rmse_seed)

    if regime == "card":
        add_baseline(
            row, "card_greedy", feats, test_feats, dims, inst, normalized,
            greedy_card(feats, dims, inst, normalized, int(value)), args, rmse_seed,
        )
    else:
        budget = float(value * inst["cost"].sum())
        add_baseline(
            row, "knap_basic_greedy", feats, test_feats, dims, inst, normalized,
            greedy_knap(feats, dims, inst, normalized, budget, "basic"), args, rmse_seed,
        )
        add_baseline(
            row, "knap_ratio_greedy", feats, test_feats, dims, inst, normalized,
            greedy_knap(feats, dims, inst, normalized, budget, "ratio"), args, rmse_seed,
        )

    rows.append(row)
    label = f"k={value}" if regime == "card" else f"bf={value:g}"
    print(f"{regime} {os.path.basename(inst_path)} {grouping} G={G} {label}: {exact['status']}", flush=True)


def write_summary(rows, out_csv):
    summary_path = os.path.splitext(out_csv)[0] + "_summary.csv"
    groups = defaultdict(list)
    for row in rows:
        key = (row["family"], row["regime"], row["grouping"], row["G"])
        groups[key].append(row)

    metric_names = [
        "card_greedy_gap_pct",
        "knap_basic_greedy_gap_pct",
        "knap_ratio_greedy_gap_pct",
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=[
            "family", "regime", "grouping", "G", "rows", "optimal_pct",
            "mean_exact_time", "mean_exact_nodes",
            "mean_card_greedy_gap_pct",
            "mean_knap_basic_greedy_gap_pct",
            "mean_knap_ratio_greedy_gap_pct",
            "mean_exact_worst_group_rmse",
            "mean_card_greedy_worst_group_rmse",
            "mean_knap_basic_greedy_worst_group_rmse",
            "mean_knap_ratio_greedy_worst_group_rmse",
            "mean_card_greedy_worst_rmse_gain_pct",
            "mean_knap_basic_greedy_worst_rmse_gain_pct",
            "mean_knap_ratio_greedy_worst_rmse_gain_pct",
            "positive_gap_pct",
        ])
        wr.writeheader()
        for key, vals in sorted(groups.items()):
            family, regime, grouping, G = key
            gaps = []
            out = {
                "family": family,
                "regime": regime,
                "grouping": grouping,
                "G": G,
                "rows": len(vals),
                "optimal_pct": 100.0 * sum(v["exact_status"] == "Optimal" for v in vals) / len(vals),
                "mean_exact_time": np.nanmean([float(v["exact_time"] or np.nan) for v in vals]),
                "mean_exact_nodes": np.nanmean([float(v["exact_nodes"] or np.nan) for v in vals]),
            }
            for metric in metric_names:
                xs = [float(v[metric]) for v in vals if metric in v and np.isfinite(v[metric])]
                out[f"mean_{metric}"] = np.nanmean(xs) if xs else ""
                gaps.extend(xs)
            exact_rmse = [float(v["exact_worst_group_rmse"]) for v in vals if "exact_worst_group_rmse" in v]
            out["mean_exact_worst_group_rmse"] = np.nanmean(exact_rmse) if exact_rmse else ""
            for prefix in ["card_greedy", "knap_basic_greedy", "knap_ratio_greedy"]:
                key = f"{prefix}_worst_group_rmse"
                xs = [float(v[key]) for v in vals if key in v and np.isfinite(v[key])]
                out[f"mean_{key}"] = np.nanmean(xs) if xs else ""
                gains = []
                for v in vals:
                    if key in v and "exact_worst_group_rmse" in v:
                        b = float(v[key])
                        e = float(v["exact_worst_group_rmse"])
                        if np.isfinite(b) and np.isfinite(e) and abs(b) > 1e-12:
                            gains.append((b - e) / b * 100.0)
                out[f"mean_{prefix}_worst_rmse_gain_pct"] = np.nanmean(gains) if gains else ""
            out["positive_gap_pct"] = 100.0 * sum(x > 1e-9 for x in gaps) / len(gaps) if gaps else ""
            wr.writerow(out)
    return summary_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="", help="Comma-separated instance files. If omitted, use --profile.")
    ap.add_argument("--instance-list-file", default="", help="Text file with one instance path per line.")
    ap.add_argument("--profile", choices=["default", "full", "mod"], default="default")
    ap.add_argument("--families", default="iid,spatial")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--regimes", default="card,knap")
    ap.add_argument("--card-ks", default="4,6,8")
    ap.add_argument("--budget-fracs", default="0.15,0.25,0.35")
    ap.add_argument("--groups", default="4")
    ap.add_argument("--groupings", default="modes")
    ap.add_argument("--time-limit", type=int, default=60)
    ap.add_argument("--rmse-reps", type=int, default=20)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--test-jitter", type=float, default=0.05)
    ap.add_argument("--noise-sd", type=float, default=1.0)
    ap.add_argument("--rmse-seed", type=int, default=20260629)
    ap.add_argument("--raw", action="store_true", help="Use raw maxmin logdet instead of standardized maximin.")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "maxmin_scaling.csv"))
    args = ap.parse_args()

    exe = os.path.join(HERE, "fair_dopt.exe")
    if not os.path.exists(exe):
        raise FileNotFoundError(f"missing {exe}; build dopt_fair first")

    if args.instance_list_file:
        with open(args.instance_list_file, "r", encoding="utf-8") as f:
            inst_paths = [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]
    elif args.instances:
        inst_paths = [x.strip() for x in args.instances.split(",") if x.strip()]
    else:
        inst_paths = default_instances(args.profile, csv_strings(args.families), csv_ints(args.seeds))
    if not inst_paths:
        raise RuntimeError("no instances selected")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    regimes = csv_strings(args.regimes)
    card_ks = csv_ints(args.card_ks)
    bfracs = csv_floats(args.budget_fracs)
    groups = csv_ints(args.groups)
    groupings = csv_strings(args.groupings)
    rows = []
    normalized = not args.raw

    for inst_path in inst_paths:
        for grouping in groupings:
            for G in groups:
                if "card" in regimes:
                    for k in card_ks:
                        run_case(rows, exe, inst_path, "card", k, G, grouping, normalized, args)
                if "knap" in regimes:
                    for bf in bfracs:
                        run_case(rows, exe, inst_path, "knap", bf, G, grouping, normalized, args)

    fieldnames = sorted({key for row in rows for key in row.keys()})
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames)
        wr.writeheader()
        wr.writerows(rows)
    summary = write_summary(rows, args.out)
    print(f"\nwrote {args.out}")
    print(f"wrote {summary}")


if __name__ == "__main__":
    main()


def trace_group(feat, sigma2, eps, S):
    """A-optimality-style aggregate: trace(M_g(S)^{-1}) for group g's information matrix,
    the same M_g used by logdet_group, just trace of the inverse instead of logdet."""
    n = feat.shape[1] if feat.ndim == 2 else 0
    if n == 0:
        return math.inf
    M = eps * np.eye(n)
    for j in S:
        v = feat[j]
        M += np.outer(v, v) / sigma2[j]
    return float(np.trace(np.linalg.inv(M)))


def se_value(feats, inst, S):
    """Worst-group standard-error aggregate: max over groups of trace(M_g(S)^{-1})
    (higher trace = larger standard errors = worse), mirroring fair_value's worst-group
    (min logdet) convention."""
    return max(trace_group(feat, inst["sigma2"], inst["eps"], S) for feat in feats)
