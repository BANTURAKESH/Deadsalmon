"""Predict `outcome` from gene expression and estimate AUC on NEW PATIENTS.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no patient ID, but some people contribute several samples. Those
samples have near-identical expression profiles, so they are grouped here and a
group is never split between training and testing. Each person counts once in
the AUC. Model settings are chosen inside the training folds only.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

N_PCS = 10          # broad shared components removed before matching samples
SAME_PERSON_R = 0.25  # residual correlation above which samples are one person
GENE_COUNTS = [10, 50, 200, None]  # None = all genes
PENALTIES = [0.1, 1.0, 10.0]       # ridge penalty per selected gene
N_REPEATS = 10


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("gene_")]]
    X = X.fillna(X.median()).fillna(0).to_numpy(float)
    return X, d["outcome"].to_numpy(int)


def find_people(X):
    """Group samples from the same person (does not use the outcome)."""
    sd = X.std(0)
    Z = (X[:, sd > 0] - X[:, sd > 0].mean(0)) / sd[sd > 0]
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(N_PCS, len(X) // 10)
    R = Z - (U[:, :k] * S[:k]) @ Vt[:k]
    D = 1 - np.corrcoef(R)
    D = np.clip((D + D.T) / 2, 0, None)
    np.fill_diagonal(D, 0)
    tree = linkage(squareform(D, checks=False), "average")
    return fcluster(tree, 1 - SAME_PERSON_R, "distance") - 1


def group_folds(y, g, n_splits, rng):
    """Stratified folds that keep every person in a single fold."""
    n_people = g.max() + 1
    label = np.array([y[g == i].mean() >= 0.5 for i in range(n_people)])
    fold = np.empty(n_people, int)
    offset = 0
    for c in (False, True):
        members = rng.permutation(np.flatnonzero(label == c))
        fold[members] = (np.arange(len(members)) + offset) % n_splits
        offset += len(members)
    return fold[g]


def fit_predict(X, y, w, train, test, settings):
    """Weighted ridge classifiers on the top genes; one column per setting."""
    A, B, t, wt = X[train], X[test], y[train].astype(float), w[train]
    wt = wt / wt.sum()
    mu = wt @ A
    sd = np.sqrt(wt @ (A - mu) ** 2)
    sd[sd == 0] = 1
    A, B = (A - mu) / sd, (B - mu) / sd
    t = t - wt @ t
    score = np.abs((wt * t) @ A)  # association with outcome, training data only
    order = np.argsort(-score)
    root = np.sqrt(wt * len(wt))
    out = []
    cache = {}
    for n_genes, penalty in settings:
        if n_genes not in cache:
            cols = order[:n_genes]
            Aw = A[:, cols] * root[:, None]
            val, vec = np.linalg.eigh(Aw @ Aw.T)
            cache[n_genes] = (B[:, cols] @ Aw.T, val, vec, len(cols))
        K, val, vec, p = cache[n_genes]
        alpha = vec @ ((vec.T @ (t * root)) / (np.clip(val, 0, None) + penalty * p))
        out.append(K @ alpha)
    return np.column_stack(out)


def usable_splits(y, g):
    people = [len(np.unique(g[y == c])) for c in (0, 1)]
    return max(2, min(5, *people))


def cross_validate(X, y, g, seed):
    """Nested grouped CV; returns the person-weighted AUC of one repeat."""
    rng = np.random.default_rng(seed)
    w = 1 / np.bincount(g)[g]
    settings = [(k, a) for k in GENE_COUNTS for a in PENALTIES]
    fold = group_folds(y, g, usable_splits(y, g), rng)
    pred = np.zeros(len(y))
    for f in np.unique(fold):
        train, test = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        gt = np.unique(g[train], return_inverse=True)[1]
        inner = group_folds(y[train], gt, usable_splits(y[train], gt), rng)
        oof = np.zeros((len(train), len(settings)))
        for h in np.unique(inner):
            oof[inner == h] = fit_predict(
                X, y, w, train[inner != h], train[inner == h], settings)
        inner_auc = [roc_auc_score(y[train], oof[:, i], sample_weight=w[train])
                     for i in range(len(settings))]
        best = settings[int(np.argmax(inner_auc))]
        p = fit_predict(X, y, w, train, test, [best])[:, 0]
        pred[test] = p
    # rank within fold so that differing score scales between folds do not matter
    for f in np.unique(fold):
        m = fold == f
        pred[m] = (rankdata(pred[m]) - 0.5) / m.sum()
    return roc_auc_score(y, pred, sample_weight=w)


def main(inp, outp):
    X, y = load(inp)
    g = find_people(X)
    aucs = [cross_validate(X, y, g, seed) for seed in range(N_REPEATS)]
    auc = float(np.mean(aucs))
    print(f"{len(y)} samples, {g.max() + 1} inferred people; "
          f"AUC {auc:.3f} (range over repeats {min(aucs):.3f}-{max(aucs):.3f})")
    with open(outp, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
