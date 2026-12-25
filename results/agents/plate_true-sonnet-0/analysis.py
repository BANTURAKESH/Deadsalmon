"""Predict progression from gene expression, without credit for assay-plate effects.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The plate is read from sample_id (PLATE-WELL). Outcome can be unevenly spread over
plates, and plates shift expression, so:
  * each gene is centred within its plate (uses no outcome labels);
  * AUC only compares a progressor with a non-progressor on the same plate;
  * whole plates are held out (leave-one-plate-out) when at least two plates
    contain both outcomes, otherwise repeated stratified cross-validation is used;
  * the number of genes and the penalty are chosen inside each training set.

Centring a new patient needs other samples from the same plate, run without regard
to outcome.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

GRID = [(k, c) for k in (20, 100, None) for c in (0.01, 0.1)]  # k=None: all genes


def load(path):
    d = pd.read_csv(path)
    y = d["outcome"].to_numpy().astype(int)
    genes = d[[c for c in d.columns if c.startswith("gene_")]]
    X = genes.fillna(genes.median()).fillna(0).to_numpy(float)
    ids = d["sample_id"].astype(str)
    plate = ids.str.extract(r"^(.+)[-_ ][A-Pa-p]\d{1,2}$")[0].fillna("unknown").to_numpy()
    return X, y, plate


def centre(X, plate):
    X = X.copy()
    for p in np.unique(plate):
        X[plate == p] -= X[plate == p].mean(axis=0)
    return X


def fit_predict(X, y, train, test, k, c):
    A, B = X[train], X[test]
    sd = A.std(axis=0)
    sd[sd == 0] = 1
    A, B = A / sd, B / sd
    if k is not None and k < A.shape[1]:
        diff = A[y[train] == 1].mean(axis=0) - A[y[train] == 0].mean(axis=0)
        keep = np.argsort(-np.abs(diff))[:k]
        A, B = A[:, keep], B[:, keep]
    model = LogisticRegression(C=c, max_iter=5000).fit(A, y[train])
    return model.decision_function(B)


def pair_counts(score, y, plate):
    """(correctly ordered pairs, all pairs) over same-plate case/control pairs."""
    won = total = 0.0
    for p in np.unique(plate):
        pos = score[(plate == p) & (y == 1)]
        neg = score[(plate == p) & (y == 0)]
        diff = pos[:, None] - neg[None, :]
        won += (diff > 0).sum() + 0.5 * (diff == 0).sum()
        total += diff.size
    return won, total


def splits(y, plate, idx, seed):
    """Train/test index pairs within the samples `idx`."""
    mixed = [p for p in np.unique(plate[idx]) if len(np.unique(y[idx][plate[idx] == p])) == 2]
    if len(mixed) >= 3 or (len(mixed) == 2 and len(np.unique(plate[idx])) >= 3):
        out = [(idx[plate[idx] != p], idx[plate[idx] == p]) for p in np.unique(plate[idx])]
    else:
        strata = np.array([f"{p}|{t}" for p, t in zip(plate[idx], y[idx])])
        n = min(5, np.bincount(y[idx], minlength=2).min())
        if n < 2:
            return []
        # Rare strata only trigger a warning in sklearn; fall back to outcome alone.
        if np.unique(strata, return_counts=True)[1].min() < n:
            strata = y[idx]
        cv = StratifiedKFold(n, shuffle=True, random_state=seed)
        out = [(idx[a], idx[b]) for a, b in cv.split(idx, strata)]
    return [(a, b) for a, b in out if len(np.unique(y[a])) == 2]


def choose(X, y, plate, train):
    """Pick (k, C) using the training samples only."""
    inner = splits(y, plate, train, seed=1)
    results = []
    for k, c in GRID:
        won = total = 0.0
        for a, b in inner:
            w, t = pair_counts(fit_predict(X, y, a, b, k, c), y[b], plate[b])
            won, total = won + w, total + t
        results.append(won / total if total else 0.5)
    return GRID[int(np.argmax(results))]


def estimate_auc(X, y, plate, repeats=3):
    X = centre(X, plate)
    idx = np.arange(len(y))
    won = total = 0.0
    for seed in range(repeats):
        for a, b in splits(y, plate, idx, seed):
            if pair_counts(np.zeros(len(b)), y[b], plate[b])[1] == 0:
                continue
            k, c = choose(X, y, plate, a)
            w, t = pair_counts(fit_predict(X, y, a, b, k, c), y[b], plate[b])
            won, total = won + w, total + t
        mixed = sum(len(np.unique(y[plate == p])) == 2 for p in np.unique(plate))
        if mixed >= 3:  # leave-one-plate-out is deterministic
            break
    # No same-plate case/control pair: plate and outcome cannot be separated.
    return won / total if total else 0.5


def main():
    X, y, plate = load(sys.argv[1])
    auc = estimate_auc(X, y, plate)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)


if __name__ == "__main__":
    main()
