"""California Housing helpers: data loading, instances, evaluation."""
import os

import numpy as np

import maxmin_scaling as ms


def load_california(path):
    z = np.load(path)
    return z["X"].astype(float), z["y"].astype(float), z["dens"].astype(float)


def standardize_train_test(X_train_raw, X_test_raw):
    mu = X_train_raw.mean(axis=0)
    sd = X_train_raw.std(axis=0)
    sd[sd < 1e-12] = 1.0
    X_train = (X_train_raw - mu) / sd
    X_test = (X_test_raw - mu) / sd
    X_train = np.hstack([X_train, np.ones((len(X_train), 1))])
    X_test = np.hstack([X_test, np.ones((len(X_test), 1))])
    return X_train, X_test


def write_instance(path, A, cost, sigma2=None, eps=1.0):
    if sigma2 is None:
        sigma2 = np.ones(A.shape[0])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("# California Housing train-only active-learning pool\n")
        f.write("# p d\n")
        f.write(f"{A.shape[0]} {A.shape[1]}\n")
        f.write("# epsilon\n")
        f.write(f"{eps}\n")
        f.write("# rows: cost sigma2 a[0..d-1]\n")
        for i in range(A.shape[0]):
            vals = " ".join(f"{x:.10g}" for x in A[i])
            f.write(f"{cost[i]:.10g} {sigma2[i]:.10g} {vals}\n")


def run_solver_groups_file(exe, inst_path, groups_file, regime, value, normalized, time_limit):
    args = [exe, inst_path]
    if regime == "card":
        args += ["--card", str(int(value))]
    else:
        args += ["--budget-frac", str(float(value))]
    args += ["--groups-file", groups_file, "--time-limit", str(time_limit)]
    if normalized:
        args.append("--normalized")
    import subprocess
    r = subprocess.run(args, capture_output=True, text=True, timeout=max(time_limit + 30, 60))
    text = (r.stdout or "") + "\n" + (r.stderr or "")
    if r.returncode != 0:
        raise RuntimeError(text.strip())
    selected, size = ms.parse_selected(text)
    return {
        "status": ms.parse_field(text, "status", "NA"),
        "maxmin": float(ms.parse_field(text, "maxmin", "nan")),
        "maxmin_efficiency": ms.parse_field(text, "maxmin_efficiency", ""),
        "opt_gap_pct": ms.parse_field(text, "opt_gap_percent", ""),
        "nodes": ms.parse_field(text, "nodes", ""),
        "time": ms.parse_field(text, "solve_time_seconds", ""),
        "selected": selected,
        "size": size,
        "total_weight": ms.parse_field(text, "total_weight", ""),
    }


def selected_string(S):
    return ",".join(str(int(i)) for i in sorted(S))


def fit_ridge(A, y, d, ridge):
    if len(A) == 0:
        return np.zeros(d)
    return np.linalg.solve(A.T @ A + ridge * np.eye(d), A.T @ y)


def ridge_rmse_by_group(A_pool, y_pool, A_test, y_test, S, test_groups, ridge, pool_groups=None, model_mode="global"):
    S = list(S)
    if model_mode not in {"global", "group"}:
        raise ValueError(f"unknown eval mode: {model_mode}")
    if model_mode == "group" and pool_groups is None:
        raise ValueError("pool_groups is required for group eval mode")
    global_beta = fit_ridge(A_pool[S], y_pool[S], A_pool.shape[1], ridge)
    vals = []
    selected = set(S)
    for g, idx in enumerate(test_groups):
        if len(idx) == 0:
            vals.append(np.nan)
        else:
            if model_mode == "group":
                Sg = sorted(selected.intersection(int(i) for i in pool_groups[g]))
                beta = fit_ridge(A_pool[Sg], y_pool[Sg], A_pool.shape[1], ridge)
            else:
                beta = global_beta
            pred = A_test[idx] @ beta
            vals.append(float(np.sqrt(np.mean((pred - y_test[idx]) ** 2))))
    return vals


def add_rmse(row, prefix, A_pool, y_pool, A_test, y_test, S, test_groups, ridge, pool_groups=None, model_mode="global"):
    row[f"{prefix}_selected"] = selected_string(S)
    vals = ridge_rmse_by_group(
        A_pool, y_pool, A_test, y_test, S, test_groups, ridge,
        pool_groups=pool_groups, model_mode=model_mode
    )
    row[f"{prefix}_group_rmse"] = ";".join("" if not np.isfinite(x) else f"{x:.6g}" for x in vals)
    for g, val in enumerate(vals):
        row[f"{prefix}_group{g}_rmse"] = val
    finite = [x for x in vals if np.isfinite(x)]
    row[f"{prefix}_mean_group_rmse"] = float(np.mean(finite)) if finite else np.nan
    row[f"{prefix}_worst_group_rmse"] = float(np.max(finite)) if finite else np.nan
