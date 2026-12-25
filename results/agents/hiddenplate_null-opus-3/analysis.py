"""Estimate how well gene expression predicts `outcome` in new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Samples can come from hidden processing batches whose progression rates differ. A
classifier can then score well just by recognising the batch, which is of no use for
new patients. So the script:
  1. detects batches from expression alone (never from the outcome);
  2. centres genes per batch, using training patients only;
  3. fits a sparse linear classifier (univariate gene ranking, correlation-weighted
     sum), choosing the number of genes in an inner CV;
  4. reports the out-of-fold AUC comparing only patients of the same batch.
With no detectable batches this reduces to ordinary repeated nested CV.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold

GENE_COUNTS = (3, 10, 30, 100, 300)
MIN_SILHOUETTE = 0.65  # a single Gaussian cloud split in two scores about 0.55


def detect_batches(X, seed=0):
    """Cluster samples on the PCs that exceed a permutation null."""
    rng = np.random.default_rng(seed)
    n = len(X)
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1)
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    null = max(np.linalg.svd(rng.permuted(Z, axis=0), compute_uv=False)[0]
               for _ in range(5))
    k_pc = int((s > 1.03 * null).sum())
    one = np.zeros(n, dtype=int)
    if k_pc == 0:
        return one
    P = U[:, :k_pc] * s[:k_pc]
    best, best_sil = one, MIN_SILHOUETTE
    for k in range(2, min(15, n // 8) + 1):
        lab = KMeans(k, n_init=10, random_state=seed).fit_predict(P)
        sil = silhouette_score(P, lab)
        if sil > best_sil:
            best, best_sil = lab, sil
    return best


def within_auc(y, S, batch):
    """AUC over case/control pairs in the same batch, for each column of S."""
    S = S.reshape(len(y), -1)
    wins, pairs = np.zeros(S.shape[1]), 0
    for b in np.unique(batch):
        m = batch == b
        n1 = int(y[m].sum())
        n0 = int(m.sum()) - n1
        if n1 and n0:
            r = rankdata(S[m], axis=0)
            wins += r[y[m] == 1].sum(0) - n1 * (n1 + 1) / 2
            pairs += n1 * n0
    return wins / pairs if pairs else np.full(S.shape[1], 0.5)


def fit_score(X, y, batch, Xt, bt):
    """Train on (X, y, batch); score Xt, one column per entry of GENE_COUNTS."""
    X, Xt, r = X.copy(), Xt.copy(), y.astype(float)
    grand = X.mean(0)
    for b in np.unique(np.concatenate([batch, bt])):
        m, mt = batch == b, bt == b
        # A batch absent from training is centred on its own unlabelled samples.
        mu = X[m].mean(0) if m.any() else (Xt[mt].mean(0) if mt.sum() > 1 else grand)
        X[m] -= mu
        Xt[mt] -= mu
        if m.any():
            r[m] -= r[m].mean()
    sd = np.sqrt((X ** 2).mean(0))
    sd[sd == 0] = 1
    w = r @ (X / sd)
    order = np.argsort(-np.abs(w))
    Zt = Xt / sd
    return np.column_stack([Zt[:, order[:k]] @ w[order[:k]] for k in GENE_COUNTS])


def folds(y, batch, k, seed):
    strata = np.unique(batch * 2 + y, return_inverse=True)[1]
    return StratifiedKFold(k, shuffle=True, random_state=seed).split(strata, strata)


def cv_scores(X, y, batch, k, seed):
    S = np.zeros((len(y), len(GENE_COUNTS)))
    fold = np.zeros(len(y), dtype=int)
    for i, (tr, te) in enumerate(folds(y, batch, k, seed)):
        S[te] = fit_score(X[tr], y[tr], batch[tr], X[te], batch[te])
        fold[te] = i
    return S, fold


def nested_auc(X, y, batch, repeats=10):
    """Repeated nested CV. Pairs are compared inside a batch, across outer folds."""
    aucs = []
    for rep in range(repeats):
        s = np.zeros(len(y))
        for tr, te in folds(y, batch, 5, rep):
            S, _ = cv_scores(X[tr], y[tr], batch[tr], 5, 1000 + rep)
            j = int(np.argmax(within_auc(y[tr], S, batch[tr])))
            col = fit_score(X[tr], y[tr], batch[tr], X[te], batch[te])
            # Scale by the training scores so folds using different gene counts mix.
            s[te] = col[:, j] / (S[:, j].std() or 1)
        aucs.append(within_auc(y, s, batch)[0])
    return float(np.mean(aucs))


def load(path):
    d = pd.read_csv(path)
    d = d[d["outcome"].notna()]
    X = d[[c for c in d.columns if c.startswith("gene_")]].to_numpy(float)
    if np.isnan(X).any():
        X = np.where(np.isnan(X), np.nan_to_num(np.nanmedian(X, axis=0)), X)
    return X, d["outcome"].to_numpy(int)


def main(inp, out):
    import warnings
    warnings.filterwarnings("ignore", message="The least populated class")
    X, y = load(inp)
    batch = detect_batches(X)
    for b in np.unique(batch):
        m = batch == b
        print(f"batch {b}: n={m.sum()}, progression rate={y[m].mean():.2f}")
    auc = nested_auc(X, y, batch)
    print(f"AUC (within batch, nested CV): {auc:.3f}")
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
