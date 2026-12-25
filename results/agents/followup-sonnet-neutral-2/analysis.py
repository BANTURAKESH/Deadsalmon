#!/usr/bin/env python3
"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC of predicting `outcome` from gene expression in NEW patients.

The file has no patient column, but one patient can contribute several samples.
Samples whose expression profiles are unusually similar are grouped as one
patient (inferred, not confirmed), and each group stays within a single fold.
The model is fixed in advance (standardised genes, ridge logistic regression),
so no model choice is tuned on the scores being reported.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

N_REPEATS = 20
N_PERMUTATIONS = 200
C = 1e-3


def infer_patients(X):
    """Average-linkage clustering on sample correlation, cut at an outlier threshold."""
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1)
    R = np.clip(np.corrcoef(Z), -1, 1)
    off = R[np.triu_indices(len(R), 1)]
    med = np.median(off)
    spread = 1.4826 * np.median(np.abs(off - med))
    threshold = max(0.15, med + 7 * spread)
    D = 1 - (R + R.T) / 2
    np.fill_diagonal(D, 0)
    tree = linkage(squareform(np.clip(D, 0, None), checks=False), method="average")
    return fcluster(tree, t=1 - threshold, criterion="distance"), threshold


def make_splits(y, groups, repeats):
    per_class = min(len(np.unique(groups[y == c])) for c in (0, 1))
    k = min(5, per_class)
    if k < 2:
        raise ValueError("need at least 2 patients in each outcome class")
    return [list(StratifiedGroupKFold(k, shuffle=True, random_state=r).split(y, y, groups))
            for r in range(repeats)]


def prepare(X, splits):
    """Per-fold features. Scaling uses training data only. A ridge penalty is
    rotation invariant, so the SVD gives the same fit as all genes, but faster."""
    out = []
    for folds in splits:
        rep = []
        for tr, te in folds:
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1
            A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
            U, S, Vt = np.linalg.svd(A, full_matrices=False)
            rep.append((tr, te, U * S, B @ Vt.T))
        out.append(rep)
    return out


def cv_auc(prepared, y, w):
    """Mean over repeats of the pooled out-of-fold AUC; patients weigh equally."""
    aucs, preds = [], []
    for rep in prepared:
        p = np.full(len(y), 0.5)
        for tr, te, A, B in rep:
            if len(np.unique(y[tr])) == 2:
                m = LogisticRegression(C=C, max_iter=2000).fit(A, y[tr], sample_weight=w[tr])
                p[te] = m.predict_proba(B)[:, 1]
        aucs.append(roc_auc_score(y, p, sample_weight=w))
        preds.append(p)
    return float(np.mean(aucs)), preds


def main(inp, outp):
    d = pd.read_csv(inp)
    d = d[d["outcome"].notna()]
    X = d.filter(regex=r"^gene_").to_numpy(float)
    X = np.where(np.isnan(X), np.nan_to_num(np.nanmedian(X, axis=0)), X)
    y = d["outcome"].to_numpy(int)

    groups, threshold = infer_patients(X)
    _, gi, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1 / counts[gi]
    w *= len(w) / w.sum()

    prepared = prepare(X, make_splits(y, groups, N_REPEATS))
    auc, preds = cv_auc(prepared, y, w)
    sizes, freq = np.unique(counts, return_counts=True)
    print("samples:", len(y), "inferred patients:", len(counts), "threshold:", round(threshold, 3))
    print("group sizes:", sizes.tolist(), "number of groups:", freq.tolist())
    print("grouped CV AUC:", round(auc, 3))

    # Bootstrap whole patients for an interval (ignores model-fitting variability).
    rng = np.random.default_rng(0)
    members = [np.flatnonzero(gi == g) for g in range(len(counts))]
    p_mean = np.mean(preds, axis=0)
    boot = []
    while len(boot) < 2000:
        idx = np.concatenate([members[g] for g in rng.integers(len(members), size=len(members))])
        if len(np.unique(y[idx])) == 2:
            boot.append(roc_auc_score(y[idx], p_mean[idx], sample_weight=w[idx]))
    print("95% patient-bootstrap interval:", np.percentile(boot, [2.5, 97.5]).round(3).tolist())

    # Permutation test: shuffle outcomes between patients, not between samples.
    if any(len(np.unique(y[m])) > 1 for m in members):
        print("permutation test skipped: outcome varies within some patients")
    else:
        first = np.array([m[0] for m in members])
        obs, _ = cv_auc(prepared[:2], y, w)
        null = [cv_auc(prepared[:2], rng.permutation(y[first])[gi], w)[0]
                for _ in range(N_PERMUTATIONS)]
        pval = (1 + np.sum(np.array(null) >= obs)) / (1 + len(null))
        print("permutation p:", round(float(pval), 4), "null mean:", round(float(np.mean(null)), 3),
              "null 95th percentile:", round(float(np.percentile(null, 95)), 3))

    with open(outp, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
