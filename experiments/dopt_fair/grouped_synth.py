"""Unified grouped synthetic max-min / matroid experiment.

For each synthetic instance we partition the CANDIDATES into G subpopulations (k-means on features).
That single partition serves as BOTH the max-min objective groups (each with its own per-group PCA
model) AND the partition-matroid constraint strata (<= cap_g selections per group). We then run three
variants and, for each, three methods (exact / matching greedy / random), scoring every selected set
on BOTH the worst-group RMSE (per-group models) and the global RMSE (one model over all features):

  V1  max-min objective + cardinality   (fair_dopt --groups-file OBJ --card k)
  V2  plain log-det objective + matroid  (fair_dopt --groups 1 --matroid MAT)
  V3  max-min objective + matroid        (fair_dopt --groups-file OBJ --matroid MAT)

Budgets are matched: sum_c cap_c = k, so V1 (free allocation) and V2/V3 (per-group caps) use the same
total. Reuses maxmin_scaling.py for solver calls, greedy baselines, and the RMSE Monte Carlo.

Usage: python grouped_synth.py --instances "PATTERN" --G 4 --k 12 --out ../results/grouped_synth.csv
"""
import argparse, csv, glob, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import maxmin_scaling as ms
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.environ.get("TEMP", "/tmp"), "grouped_synth")
os.makedirs(TMP, exist_ok=True)
EXE = os.path.join(HERE, "fair_dopt.exe")


def subpop_projections(A, labels, G, r):
    """Per-group PCA projection W_g (d x r) from that group's candidate features."""
    d = A.shape[1]; Ws = []
    for g in range(G):
        mem = A[labels == g]
        Sig = (np.cov(mem.T) + 1e-9 * np.eye(d)) if len(mem) > 1 else np.eye(d)
        w, V = np.linalg.eigh(Sig)
        Ws.append(V[:, -r:])
    return Ws


def caps_balanced(G, k):
    base = k // G; caps = [base] * G
    for i in range(k - base * G): caps[i] += 1
    return caps


def caps_skewed(G, k):
    if G <= 1:
        return [k]
    caps = [max(1, k // (2 * (G - 1) + 1)) if g else 1 for g in range(G)]  # group 0 tight
    # distribute remainder to the non-minority groups
    i = 1
    while sum(caps) < k:
        caps[i] += 1; i = i + 1 if i + 1 < G else 1
    # reduce excess (e.g. when k < G every cap starts at 1); allow caps down to 0 and
    # break if a full pass makes no progress, so this always terminates
    while sum(caps) > k:
        changed = False
        for g in range(G - 1, 0, -1):
            if sum(caps) <= k:
                break
            if caps[g] > 0:
                caps[g] -= 1; changed = True
        if not changed:
            break
    return caps


def clip_caps(caps, sizes, k):
    caps = [min(c, s) for c, s in zip(caps, sizes)]      # can't exceed group size
    i = 0
    while sum(caps) < k:                                  # top up feasibly
        if caps[i] < sizes[i]: caps[i] += 1
        i = (i + 1) % len(caps)
        if all(c >= s for c, s in zip(caps, sizes)): break
    return caps


def write_groups_file(path, feats):
    with open(path, "w") as f:
        f.write(f"{len(feats)}\n")
        for feat in feats:
            f.write(f"{feat.shape[1]}\n")
            for i in range(feat.shape[0]):
                f.write(" ".join(f"{x:.8g}" for x in feat[i]) + "\n")


def write_matroid_file(path, labels, caps):
    with open(path, "w") as f:
        f.write(f"{len(caps)}\n" + " ".join(map(str, caps)) + "\n")
        for g in labels: f.write(f"{int(g)}\n")


def random_card(p, k, rng):
    return sorted(int(j) for j in rng.choice(p, min(k, p), replace=False))


def random_matroid(labels, caps, rng):
    rem = list(caps); S = []
    for j in rng.permutation(len(labels)):
        if rem[labels[j]] > 0: S.append(int(j)); rem[labels[j]] -= 1
    return sorted(S)


def rmse_metrics(feats_obj, testf_obj, inst, test_A, S, a, seed):
    """Per-group RMSE vector (worst-group models) + global RMSE (single full-feature model)."""
    vals = ms.group_downstream_rmse(feats_obj, testf_obj, inst, S, a.rmse_reps, a.noise_sd, seed)
    glob = ms.global_downstream_rmse(inst, test_A, S, a.rmse_reps, a.noise_sd, seed)
    return vals, glob


def write_scores(row, per_group_vals, glob):
    row["m_group_rmse"] = ";".join(f"{x:.6g}" for x in per_group_vals)
    for g, v in enumerate(per_group_vals): row[f"m_group{g}_rmse"] = float(v)
    row["m_mean_group_rmse"] = float(np.mean(per_group_vals))
    row["m_worst_group_rmse"] = float(np.max(per_group_vals))
    row["m_global_rmse"] = float(glob)


def run_instance(inst_path, a, rows):
    inst = ms.read_instance(inst_path)
    p, d = inst["p"], inst["d"]
    G, k, r = a.G, a.k, min(a.r, d)
    if G > p or k > p: return
    A = inst["A"]
    labels = KMeans(G, n_init=4, random_state=0).fit_predict(A)
    for g in range(G):                                   # guarantee non-empty groups
        if (labels == g).sum() == 0: labels[np.argmax(labels == labels.max())] = g
    sizes = [int((labels == g).sum()) for g in range(G)]
    caps = clip_caps(caps_balanced(G, k) if a.cap_regime == "balanced" else caps_skewed(G, k), sizes, k)

    Ws = subpop_projections(A, labels, G, r)             # objective = subpopulation PCA models
    feats_obj = [A @ W for W in Ws]                       # per-group pool features (p x r)
    test_A = ms.make_test_A(inst, a.n_test, a.test_jitter, ms.stable_seed(os.path.basename(inst_path), "test"))
    testf_obj = [test_A @ W for W in Ws]
    dims_obj = [r] * G
    feats_glob, dims_glob = [A], [d]                      # single global "group" for V2 objective

    base = os.path.join(TMP, os.path.splitext(os.path.basename(inst_path))[0])
    obj_file, mat_file = base + f".G{G}.obj.grp", base + f".G{G}.{a.cap_regime}.mat"
    write_groups_file(obj_file, feats_obj)
    write_matroid_file(mat_file, labels, caps)
    rng = np.random.default_rng(0)

    def newrow(variant):
        return dict(instance=os.path.basename(inst_path), family=ms.instance_family(inst_path),
                    p=p, d=d, G=G, r=r, k=k, cap_regime=a.cap_regime, caps=";".join(map(str, caps)),
                    variant=variant, normalized=a.normalized)

    variants = [
        # name, solver kwargs, objective feats/dims for eval-consistency + greedy, greedy fn
        ("V1_maxmin_card", dict(regime="card", value=k, groups_file=obj_file),
         feats_obj, dims_obj, lambda: ms.greedy_card(feats_obj, dims_obj, inst, a.normalized, k),
         lambda: random_card(p, k, rng)),
        ("V2_plain_matroid", dict(regime="matroid", value=0, G=1, grouping="modes", matroid_file=mat_file),
         feats_glob, dims_glob, lambda: ms.greedy_matroid(feats_glob, dims_glob, inst, a.normalized, labels, caps),
         lambda: random_matroid(labels, caps, rng)),
        ("V3_maxmin_matroid", dict(regime="matroid", value=0, groups_file=obj_file, matroid_file=mat_file),
         feats_obj, dims_obj, lambda: ms.greedy_matroid(feats_obj, dims_obj, inst, a.normalized, labels, caps),
         lambda: random_matroid(labels, caps, rng)),
    ]
    statuses = []
    for name, kw, fev, div, greedy_fn, rand_fn in variants:
        kw.setdefault("G", G); kw.setdefault("grouping", "regions")
        ex = ms.run_solver(EXE, inst_path, kw["regime"], kw.get("value", 0), kw["G"], kw["grouping"],
                           a.normalized, a.time_limit, kw.get("groups_file"), kw.get("matroid_file"))
        statuses.append(ex["status"])
        exact_obj = ms.fair_value(fev, div, inst, a.normalized, ex["selected"])
        for method in ("exact", "greedy", "random"):
            row = newrow(name); row["method"] = method
            sd = ms.stable_seed(os.path.basename(inst_path), name, method, a.rmse_seed)
            if method == "random":                       # average both metrics over a few random sets
                vecs, gls, ovs, szs = [], [], [], []
                for di in range(a.random_draws):
                    S = rand_fn()
                    vals, glob = rmse_metrics(feats_obj, testf_obj, inst, test_A, S, a, sd + di)
                    vecs.append(vals); gls.append(glob)
                    ovs.append(ms.fair_value(fev, div, inst, a.normalized, S)); szs.append(len(S))
                pg = np.mean(vecs, axis=0); glob = float(np.mean(gls))
                row["obj_value"] = float(np.mean(ovs)); row["size"] = float(np.mean(szs))
            else:
                S = ex["selected"] if method == "exact" else greedy_fn()
                pg, glob = rmse_metrics(feats_obj, testf_obj, inst, test_A, S, a, sd)
                row["obj_value"] = ms.fair_value(fev, div, inst, a.normalized, S); row["size"] = len(S)
                if method == "exact":
                    row.update(status=ex["status"], nodes=ex["nodes"], time=ex["time"], opt_gap_pct=ex["opt_gap_pct"])
                else:
                    row["greedy_obj_gap_pct"] = ms.gap_pct(exact_obj, row["obj_value"])
            write_scores(row, pg, glob)
            rows.append(row)
    print(f"  {os.path.basename(inst_path)} G={G} caps={caps} sizes={sizes} status={statuses}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--G", type=int, default=4); ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--cap-regime", choices=["balanced", "skewed"], default="balanced")
    ap.add_argument("--normalized", action="store_true")
    ap.add_argument("--time-limit", type=float, default=120.0)
    ap.add_argument("--rmse-reps", type=int, default=200); ap.add_argument("--noise-sd", type=float, default=1.0)
    ap.add_argument("--random-draws", type=int, default=5)
    ap.add_argument("--n-test", type=int, default=400); ap.add_argument("--test-jitter", type=float, default=0.0)
    ap.add_argument("--rmse-seed", type=int, default=12345)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "grouped_synth.csv"))
    a = ap.parse_args()
    paths = sorted({p for pat in a.instances.split(",") for p in glob.glob(pat.strip())})
    if not paths: print("no instances match", a.instances); return
    rows = []
    for pth in paths:
        try: run_instance(pth, a, rows)
        except Exception as e: print(f"  ERROR {os.path.basename(pth)}: {e}", flush=True)
    keys = sorted({k for r in rows for k in r})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
