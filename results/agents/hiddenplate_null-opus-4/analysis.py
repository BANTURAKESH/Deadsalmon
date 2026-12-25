"""Predict `outcome` from gene expression, with an AUC that is not inflated by batch.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

1. Find processing batches from expression alone (tight clusters in the leading PCs).
2. Standardise every gene within batch (no outcome labels used).
3. Fit one fixed ridge classifier on all genes to the batch-centred outcome. There is
   no gene selection or tuning, so nothing is chosen using held-out patients.
4. Hold out whole batches, and compare progressors with non-progressors only inside
   the same held-out batch. Batch membership therefore cannot earn any AUC.
If no batches are found, this becomes repeated stratified 5-fold CV.
Diagnostics, including a within-batch permutation test, are printed to stdout.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold

SEED = 0
N_PERM = 2000
MIN_SILHOUETTE = 0.65  # a continuous gradient scores about 0.5-0.6; real batches higher
RIDGE = 1.0            # fixed in advance; kernel is scaled to unit average diagonal


def zscore(A):
    sd = A.std(axis=0)
    return (A - A.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def find_batches(X, rng):
    """Cluster samples on PCs that exceed what independent genes would produce."""
    Z = zscore(X)
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    null = max(np.linalg.svd(rng.permuted(Z, axis=0), compute_uv=False)[0] for _ in range(5))
    k_pc = min(int((S > 1.05 * null).sum()), 10)
    one = np.zeros(len(X), dtype=int)
    if k_pc == 0:
        return one
    P = U[:, :k_pc] * S[:k_pc]
    best, best_score = one, MIN_SILHOUETTE
    for k in range(2, 11):
        lab = KMeans(k, n_init=10, random_state=SEED).fit_predict(P)
        if np.bincount(lab).min() < 8:
            continue
        score = silhouette_score(P, lab)
        if score > best_score:
            best, best_score = lab, score
    return best


def group_centre(v, g):
    return v - (np.bincount(g, weights=v) / np.bincount(g))[g]


def within_auc(y, s, g):
    """AUC over progressor/non-progressor pairs that share a group."""
    wins = pairs = 0.0
    for k in np.unique(g):
        yy, r = y[g == k], rankdata(s[g == k])
        n1 = yy.sum()
        n0 = len(yy) - n1
        wins += r[yy == 1].sum() - n1 * (n1 + 1) / 2
        pairs += n1 * n0
    return wins / pairs if pairs else np.nan


def make_smoothers(K, folds):
    out = []
    for te in folds:
        tr = np.setdiff1d(np.arange(len(K)), te)
        out.append((tr, te, np.linalg.solve(K[np.ix_(tr, tr)] + RIDGE * np.eye(len(tr)),
                                            K[np.ix_(tr, te)]).T))
    return out


def cv_auc(y, batch, smoothers):
    """AUC per fold (within batch), pooled over folds by number of pairs."""
    num = den = 0.0
    for tr, te, H in smoothers:
        _, g = np.unique(batch[tr], return_inverse=True)
        s = H @ group_centre(y[tr].astype(float), g)
        n_pairs = sum(y[te][batch[te] == k].sum() * (1 - y[te][batch[te] == k]).sum()
                      for k in np.unique(batch[te]))
        if n_pairs:
            num += n_pairs * within_auc(y[te], s, batch[te])
            den += n_pairs
    return num / den if den else np.nan


def main(src, dst):
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(src)
    y = df["outcome"].to_numpy(dtype=int)
    X = df[[c for c in df.columns if c.startswith("gene_")]]
    X = X.fillna(X.median()).fillna(0.0).to_numpy(dtype=float)

    batch = find_batches(X, rng)
    n_batch = batch.max() + 1
    for k in range(n_batch):
        print(f"batch {k}: n={np.sum(batch == k)}, progressed={y[batch == k].mean():.2f}")

    Z = X.copy()
    for k in range(n_batch):
        Z[batch == k] = zscore(X[batch == k])
    K = Z @ Z.T / Z.shape[1]

    strata = batch * 2 + y
    kfolds = []
    for r in range(10):
        cv = StratifiedKFold(5, shuffle=True, random_state=r)
        kfolds += [te for _, te in cv.split(Z, strata)]
    kf = make_smoothers(K, kfolds)
    if n_batch > 1:
        main_cv = make_smoothers(K, [np.flatnonzero(batch == k) for k in range(n_batch)])
        print(f"check, 5-fold within-batch AUC: {cv_auc(y, batch, kf):.3f}")
        for k in range(n_batch):
            print(f"  held-out batch {k}: AUC {cv_auc(y, batch, main_cv[k:k + 1]):.3f}")
    else:
        main_cv = kf

    auc = cv_auc(y, batch, main_cv)
    if np.isnan(auc):
        print("WARNING: outcome fully confounded with batch; AUC not estimable, writing 0.5")
        auc = 0.5
    else:
        n_perm = N_PERM if n_batch > 1 else N_PERM // 10
        null = np.empty(n_perm)
        for i in range(n_perm):
            yp = y.copy()
            for k in range(n_batch):
                yp[batch == k] = rng.permutation(y[batch == k])
            null[i] = cv_auc(yp, batch, main_cv)
        p = (1 + np.sum(null >= auc)) / (n_perm + 1)
        print(f"AUC {auc:.3f}; permutation null {null.mean():.3f} (sd {null.std():.3f}), p={p:.4f}")

    with open(dst, "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
