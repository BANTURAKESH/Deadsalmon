"""python3 analysis.py INPUT.csv OUTPUT.json

Predict `outcome` from gene_* and estimate AUC on NEW patients.

The file has several samples per person but no person ID. A random split puts the
same person in train and test and the model recognises the person, not the disease.
So: (1) recover persons from expression similarity (labels never used),
(2) repeated 5-fold CV with whole persons held out, all fitting inside the
training folds, (3) every person counts equally in both fitting and AUC.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

N_PCS = 10       # broad shared variation removed before matching samples
REPEATS = 20
C_RIDGE = 1.0    # on a kernel scaled to unit mean diagonal; fixed, not tuned


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("gene_")]].to_numpy(float)
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    return X[:, X.std(0) > 0], d["outcome"].to_numpy(int)


def similarity_z(Z, k=N_PCS):
    """Sample-sample correlation without the top PCs, as robust z-scores."""
    Z = Z - Z.mean(0)
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    C = np.corrcoef(Z - (u[:, :k] * s[:k]) @ vt[:k])
    c = C[np.triu_indices(len(C), 1)]
    m = np.median(c)
    z = (C - m) / (1.4826 * np.median(np.abs(c - m)))
    np.fill_diagonal(z, 0)
    return z


def find_persons(X):
    """Group samples from the same person; does not look at the outcome."""
    Z = (X - X.mean(0)) / X.std(0)
    z = similarity_z(Z)
    cut = 6.0
    for _ in range(3):
        a, b = np.where(np.triu(z > cut))
        if len(a) < 10:              # too few repeats to learn gene stability
            break
        # up-weight genes that are stable within a person
        within = ((Z[a] - Z[b]) ** 2).mean(0) / 2
        icc = np.clip(1 - within, 0, 0.98)
        z = similarity_z(Z * np.sqrt(icc / (1 - icc)))
        cut = 5.0
    return connected_components(z > 4.5)[1]


def cv_scores(X, y, g, repeats=REPEATS, seed=0):
    """Mean held-out AUC and mean held-out score, folds made of whole persons."""
    w = 1.0 / np.bincount(g)[g]
    persons = np.unique(g)
    py = np.array([round(y[g == p].mean()) for p in persons])
    n_splits = min(5, np.bincount(py, minlength=2).min())
    aucs, total = [], np.zeros(len(y))
    for r in range(repeats):
        cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed + r)
        for _, te_p in cv.split(persons, py):
            te = np.isin(g, persons[te_p])
            tr = ~te
            mu = np.average(X[tr], axis=0, weights=w[tr])
            sd = X[tr].std(0) + 1e-9
            A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
            # ridge logistic regression on all genes, via the sample-space basis
            val, vec = np.linalg.eigh(A @ A.T)
            keep = val > val.max() * 1e-9
            val, vec = val[keep], vec[:, keep]
            scale = np.sqrt((A ** 2).sum(1).mean())
            F = vec * np.sqrt(val) / scale
            T = (B @ A.T) @ vec / np.sqrt(val) / scale
            m = LogisticRegression(C=C_RIDGE, class_weight="balanced", max_iter=2000)
            s = m.fit(F, y[tr], sample_weight=w[tr]).decision_function(T)
            total[te] += s / repeats
            if len(set(y[te])) == 2:
                aucs.append(roc_auc_score(y[te], s, sample_weight=w[te]))
    return float(np.mean(aucs)), total


def main():
    X, y = load(sys.argv[1])
    g = find_persons(X)
    auc, _ = cv_scores(X, y, g)
    print(f"{len(y)} samples, {g.max() + 1} persons, AUC on new persons {auc:.3f}")
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
