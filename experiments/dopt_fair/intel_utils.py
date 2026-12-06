"""Intel Berkeley helpers: sensor log loading, train/test splits, POD instances, evaluation."""
import csv
import os

import numpy as np


VAR_COL = {
    "temperature": 4,
    "humidity": 5,
    "light": 6,
    "voltage": 7,
}


VAR_RANGE = {
    "temperature": (-20.0, 60.0),
    "humidity": (0.0, 100.0),
    "light": (0.0, 2000.0),
    "voltage": (1.5, 3.5),
}


def load_intel_matrix(csv_path, variable):
    col = VAR_COL[variable]
    lo, hi = VAR_RANGE[variable]
    by_epoch = {}
    mask_epoch = {}
    max_mote = 0
    parsed = skipped = 0
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        for tok in rd:
            if len(tok) < 8:
                skipped += 1
                continue
            try:
                epoch = int(tok[2])
                mote = int(tok[3])
                val = float(tok[col])
            except Exception:
                skipped += 1
                continue
            if mote < 1 or mote > 60 or val < lo or val > hi:
                skipped += 1
                continue
            if epoch not in by_epoch:
                by_epoch[epoch] = np.zeros(60, dtype=float)
                mask_epoch[epoch] = np.zeros(60, dtype=bool)
            by_epoch[epoch][mote - 1] = val
            mask_epoch[epoch][mote - 1] = True
            max_mote = max(max_mote, mote)
            parsed += 1

    epochs = np.array(sorted(by_epoch), dtype=np.int64)
    X = np.zeros((len(epochs), max_mote), dtype=float)
    M = np.zeros((len(epochs), max_mote), dtype=bool)
    for r, epoch in enumerate(epochs):
        X[r] = by_epoch[int(epoch)][:max_mote]
        M[r] = mask_epoch[int(epoch)][:max_mote]
    return epochs, X, M, {"parsed": parsed, "skipped": skipped, "sensors": max_mote}


def centered_fill(X, M, mean):
    return np.where(M, X - mean, 0.0)


def train_pod_instance(X_train, M_train, d, out_path, cost_scale=1.0):
    cnt = M_train.sum(axis=0)
    mean = np.divide(
        (X_train * M_train).sum(axis=0),
        np.maximum(cnt, 1),
        out=np.zeros(X_train.shape[1], dtype=float),
        where=np.maximum(cnt, 1) > 0,
    )
    Xc = centered_fill(X_train, M_train, mean)
    denom = max(Xc.shape[0] - 1, 1)
    cov = (Xc.T @ Xc) / denom
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]
    d_eff = min(d, X_train.shape[1])
    lam1 = max(float(evals[0]), 1e-12)
    A = evecs[:, :d_eff] * np.sqrt(evals[:d_eff] / lam1)

    rng = np.random.default_rng(12345)
    jitter = rng.uniform(0.8, 1.2, size=A.shape[0])
    eps = 1.0
    sigma2 = np.ones(A.shape[0])
    norm2 = (A * A).sum(axis=1)
    cost = cost_scale * np.log1p(norm2 / eps) * jitter

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        f.write("# D-optimal design instance (Intel Berkeley train-only temporal split)\n")
        f.write("# p d\n")
        f.write(f"{A.shape[0]} {d_eff}\n")
        f.write("# epsilon\n")
        f.write(f"{eps}\n")
        f.write("# rows: cost sigma2 a[0..d-1]\n")
        for i in range(A.shape[0]):
            vals = " ".join(f"{x:.10g}" for x in A[i])
            f.write(f"{cost[i]:.10g} {sigma2[i]:.10g} {vals}\n")

    total = float(np.maximum(evals, 0.0).sum())
    captured = float(np.maximum(evals[:d_eff], 0.0).sum())
    probs = evals / total if total > 1e-12 else np.ones_like(evals) / len(evals)
    positive = probs[probs > 1e-12]
    eff_rank = float(np.exp(-(positive * np.log(positive)).sum()))
    r90 = int(np.searchsorted(np.cumsum(probs), 0.90) + 1) if total > 1e-12 else 0
    return {
        "A": A,
        "mean": mean,
        "evals": evals,
        "variance_captured": captured / total if total > 1e-12 else 0.0,
        "effective_rank": eff_rank,
        "r90": r90,
    }


def temporal_group_rmse(Xtr_c, Xte_c, S, projectors, ridge):
    S = list(S)
    vals = []
    for kind, payload in projectors:
        if kind != "regions":
            raise ValueError("temporal Intel downstream currently expects grouping=regions")
        members = np.asarray(payload, dtype=int)
        Ytr = Xtr_c[:, members]
        Yte = Xte_c[:, members]
        if S:
            Xs_tr = Xtr_c[:, S]
            Xs_te = Xte_c[:, S]
            reg = ridge * np.eye(len(S))
            beta = np.linalg.solve(Xs_tr.T @ Xs_tr + reg, Xs_tr.T @ Ytr)
            pred = Xs_te @ beta
        else:
            pred = np.zeros_like(Yte)
        vals.append(float(np.sqrt(np.mean((pred - Yte) ** 2))))
    return vals


def split_bounds(n, split, splits, train_frac, test_frac):
    block = int(round(n * (train_frac + test_frac)))
    block = min(max(block, 10), n)
    train_len = int(round(block * train_frac / (train_frac + test_frac)))
    test_len = block - train_len
    max_start = max(n - block, 0)
    start = int(round(max_start * split / max(splits - 1, 1)))
    train = np.arange(start, start + train_len)
    test = np.arange(start + train_len, start + train_len + test_len)
    return train, test
