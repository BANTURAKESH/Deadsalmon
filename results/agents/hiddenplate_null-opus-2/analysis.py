"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimate how well gene expression predicts `outcome` in new patients.

Processing batches show up as discrete expression clusters. When progression rates
differ by batch, a classifier can score well by recognising the batch alone. So:
  1. batches are found from expression only (never from the outcome);
  2. inside each training fold, batch shifts are removed and classes are weighted
     equally within batch;
  3. AUC is computed only over (progressed, not progressed) pairs of held-out
     patients from the SAME batch, where batch identity cannot help.
If no batches are found this reduces to ordinary cross-validated AUC.
All supervised steps (gene selection included) happen inside the training folds.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score

N_REPEATS, N_FOLDS, TOP_GENES = 10, 5, 50


def find_batches(X, seed=0):
    """Discrete expression clusters, or a single batch if there are none."""
    rng = np.random.default_rng(seed)
    n = len(X)
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    # Parallel analysis: components larger than in column-shuffled data.
    null = max(np.linalg.svd(rng.permuted(Z, axis=0), compute_uv=False)[0]
               for _ in range(5))
    n_pc = int(min((S > 1.05 * null).sum(), 10))
    if n_pc == 0:
        return np.zeros(n, int)
    P = U[:, :n_pc] * S[:n_pc]
    best, labels = 0.5, np.zeros(n, int)  # silhouette needed to call clusters
    for k in range(2, min(n_pc + 3, n // 8) + 1):
        c = KMeans(k, n_init=20, random_state=seed).fit_predict(P)
        s = silhouette_score(P, c)
        if np.bincount(c).min() >= 5 and s > best:
            best, labels = s, c
    return labels


def folds(y, b, rng):
    """Random folds stratified by batch and outcome."""
    f = np.empty(len(y), int)
    start = 0
    for k in np.unique(b):
        for v in (0, 1):
            i = rng.permutation(np.flatnonzero((b == k) & (y == v)))
            f[i] = (start + np.arange(len(i))) % N_FOLDS
            start += len(i)
    return f


def fit_predict(X, y, b, tr, te):
    """Train on `tr`, score `te`. Test-batch offsets do not alter within-batch AUC."""
    Xc, w, use = X[tr].copy(), np.zeros(len(tr)), np.zeros(len(tr), bool)
    offset = {}
    for k in np.unique(b[tr]):
        m = b[tr] == k
        pos, neg = m & (y[tr] == 1), m & (y[tr] == 0)
        if pos.any() and neg.any():
            # Midpoint of class means: removes the batch shift, not the outcome effect.
            offset[k] = (X[tr][pos].mean(0) + X[tr][neg].mean(0)) / 2
            Xc[m] -= offset[k]
            w[pos], w[neg] = m.sum() / pos.sum(), m.sum() / neg.sum()
            use |= m
    if not use.any():
        return np.zeros(len(te))
    Xc, yt, w, bt = Xc[use], y[tr][use], w[use] / w[use].mean(), b[tr][use]
    Xt = X[te] - np.array([offset.get(k, X[te][b[te] == k].mean(0)) for k in b[te]])
    sd = Xc.std(0) + 1e-9
    Xc, Xt = Xc / sd, Xt / sd

    # Within-batch association of each gene with outcome, for gene selection.
    num = 0
    for k in np.unique(bt):
        m = bt == k
        num = num + (yt[m] - yt[m].mean()) @ Xc[m]
    top = np.argsort(-np.abs(num))[:TOP_GENES]

    # Equal-weight blend of a dense ridge model and a sparse one.
    out = np.zeros(len(te))
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    for A, B, C in ((U * S, Xt @ Vt.T, 1e-3), (Xc[:, top], Xt[:, top], 1e-2)):
        m = LogisticRegression(C=C, max_iter=2000).fit(A, yt, sample_weight=w)
        out += m.decision_function(B) / (m.decision_function(A).std() + 1e-12)
    return out


def pair_counts(s, y, b):
    """Concordant and total (progressed, not) pairs within batch."""
    win = tot = 0.0
    for k in np.unique(b):
        d = s[(b == k) & (y == 1)][:, None] - s[(b == k) & (y == 0)][None, :]
        win, tot = win + (d > 0).sum() + 0.5 * (d == 0).sum(), tot + d.size
    return win, tot


def cv_auc(X, y, b, repeats=N_REPEATS, seed=0):
    rng = np.random.default_rng(seed)
    win = tot = 0.0
    for _ in range(repeats):
        f = folds(y, b, rng)
        for k in range(N_FOLDS):
            tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
            a, n = pair_counts(fit_predict(X, y, b, tr, te), y[te], b[te])
            win, tot = win + a, tot + n
    if tot == 0:
        print("WARNING: batch and outcome fully confounded; AUC not estimable")
        return 0.5
    return win / tot


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("gene_")]].astype(float)
    return X.fillna(X.median()).fillna(0).to_numpy(), d["outcome"].to_numpy(int)


def main(src, dst):
    X, y = load(src)
    b = find_batches(X)
    for k in np.unique(b):
        print(f"batch {k}: n={(b == k).sum()}, progression rate={y[b == k].mean():.2f}")
    auc = float(cv_auc(X, y, b))
    print(f"cross-validated within-batch AUC = {auc:.3f}")
    with open(dst, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
