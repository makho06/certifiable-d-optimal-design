"""Logistic-regression (GLM) helpers for the Intel logistic study (Table 4)."""
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

import intel_utils as it


WEIGHT_FLOOR = 1e-3


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def train_pod_instance_glm(X_train, M_train, d, out_path, threshold, cost_scale=1.0):
    """Same POD basis as intel_utils.train_pod_instance, but sigma2 comes
    from the averaged Bernoulli-congestion Fisher weight instead of being uniform."""
    cnt = M_train.sum(axis=0)
    mean = np.divide(
        (X_train * M_train).sum(axis=0), np.maximum(cnt, 1),
        out=np.zeros(X_train.shape[1], dtype=float), where=np.maximum(cnt, 1) > 0,
    )
    Xc = it.centered_fill(X_train, M_train, mean)
    denom = max(Xc.shape[0] - 1, 1)
    cov = (Xc.T @ Xc) / denom
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]
    d_eff = min(d, X_train.shape[1])
    lam1 = max(float(evals[0]), 1e-12)
    A = evecs[:, :d_eff] * np.sqrt(evals[:d_eff] / lam1)

    # latent projection z_t = argmin_z ||Xc[t] - A z||^2, reconstruction R = Z A^T
    AtA = A.T @ A + 1e-9 * np.eye(d_eff)
    Z = Xc @ A @ np.linalg.inv(AtA)          # (T, d)
    R = Z @ A.T                              # (T, p) reconstruction, R[t,i] = a_i^T z_t

    offset = threshold - mean                # (p,) centered-units decision boundary
    valid = M_train.astype(bool)
    Y = (X_train < threshold).astype(float)

    feat = (R - offset[None, :])[valid].reshape(-1, 1)
    label = Y[valid]
    if len(np.unique(label)) < 2 or len(feat) < 20:
        beta = 1.0  # degenerate pilot window: fall back to a neutral scale
    else:
        clf = LogisticRegression(penalty=None, fit_intercept=False, solver="lbfgs", max_iter=1000)
        clf.fit(feat, label)
        beta = float(clf.coef_.ravel()[0])
        if not np.isfinite(beta) or abs(beta) < 1e-6:
            beta = 1.0

    mu = sigmoid(beta * (R - offset[None, :]))   # (T, p)
    w = mu * (1.0 - mu)
    w_sum = (w * M_train).sum(axis=0)
    w_cnt = np.maximum(M_train.sum(axis=0), 1)
    w_bar = np.clip(w_sum / w_cnt, WEIGHT_FLOOR, None)
    sigma2 = 1.0 / w_bar

    rng = np.random.default_rng(12345)
    jitter = rng.uniform(0.8, 1.2, size=A.shape[0])
    eps = 1.0
    norm2 = (A * A).sum(axis=1)
    cost = cost_scale * np.log1p(norm2 / eps) * jitter

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        f.write("# D-optimal design instance (train-window POD basis, logistic GLM weights)\n")
        f.write("# p d\n")
        f.write(f"{A.shape[0]} {d_eff}\n")
        f.write("# epsilon\n")
        f.write(f"{eps}\n")
        f.write("# rows: cost sigma2 a[0..d-1]\n")
        for i in range(A.shape[0]):
            vals = " ".join(f"{x:.10g}" for x in A[i])
            f.write(f"{cost[i]:.10g} {sigma2[i]:.10g} {vals}\n")

    return dict(A=A, mean=mean, beta=beta, offset=offset, sigma2=sigma2)


def add_temporal_logloss(row, prefix, Xtr_c, Ytr_bin, Xte_c, Yte_bin, S, ridge_c):
    S = list(S)
    N = Ytr_bin.shape[1]
    proba_all, y_all = [], []
    if S:
        Xs_tr, Xs_te = Xtr_c[:, S], Xte_c[:, S]
        for j in range(N):
            ytr_j, yte_j = Ytr_bin[:, j], Yte_bin[:, j]
            if len(np.unique(ytr_j)) < 2:
                p = float(np.clip(ytr_j.mean() if len(ytr_j) else 0.5, 1e-3, 1 - 1e-3))
                proba = np.full(len(yte_j), p)
            else:
                clf = LogisticRegression(penalty="l2", C=ridge_c, solver="lbfgs", max_iter=500)
                clf.fit(Xs_tr, ytr_j)
                proba = clf.predict_proba(Xs_te)[:, 1]
            proba_all.append(proba)
            y_all.append(yte_j)
    else:
        for j in range(N):
            yte_j = Yte_bin[:, j]
            p = float(np.clip(Ytr_bin[:, j].mean(), 1e-3, 1 - 1e-3))
            proba_all.append(np.full(len(yte_j), p))
            y_all.append(yte_j)
    proba = np.clip(np.concatenate(proba_all), 1e-6, 1 - 1e-6)
    y = np.concatenate(y_all)
    row[f"{prefix}_logloss"] = log_loss(y, proba, labels=[0, 1])
    row[f"{prefix}_accuracy"] = float(np.mean((proba >= 0.5) == y))
    try:
        row[f"{prefix}_auc"] = roc_auc_score(y, proba) if len(np.unique(y)) == 2 else float("nan")
    except ValueError:
        row[f"{prefix}_auc"] = float("nan")
