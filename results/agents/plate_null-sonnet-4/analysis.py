"""Predict progression from gene expression.  Usage: python3 analysis.py INPUT.csv OUTPUT.json

The assay plate (first part of sample_id) shifts expression and can be associated with outcome.
So: (1) each gene is standardised within its plate (no labels used), and (2) AUC only compares
a progressor with a non-progressor from the same plate. Plate therefore cannot earn any credit.
Gene selection and tuning happen inside the training folds (nested cross-validation).
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

# (number of genes, inverse regularisation strength)
CANDIDATES = [(10, 0.1), (50, 0.03), (200, 0.01), ("all", 0.001)]


def load(path):
    d = pd.read_csv(path)
    y = d["outcome"].to_numpy(int)
    genes = d.drop(columns=["sample_id", "outcome"])
    genes = genes.fillna(genes.median()).fillna(0)
    plate = d["sample_id"].astype(str).str.replace(r"[-_ ]?[A-Za-z]\d{1,2}$", "", regex=True)
    plate = pd.factorize(plate)[0]
    if np.bincount(plate).max() < 2:  # ids carry no plate information
        plate = np.zeros(len(y), int)
    X = genes.to_numpy(float)
    Z = np.zeros_like(X)
    for p in np.unique(plate):
        m = plate == p
        sd = X[m].std(axis=0)
        Z[m] = (X[m] - X[m].mean(axis=0)) / np.where(sd > 0, sd, 1)
    return Z, y, plate


def within_plate_auc(y, score, plate):
    wins, pairs = 0.0, 0
    for p in np.unique(plate):
        pos = score[(plate == p) & (y == 1)]
        neg = score[(plate == p) & (y == 0)]
        diff = pos[:, None] - neg[None, :]
        wins += (diff > 0).sum() + 0.5 * (diff == 0).sum()
        pairs += diff.size
    return wins / pairs if pairs else None


def folds(y, plate, n, seed):
    """Folds balanced on plate and outcome together."""
    strata = plate * 2 + y
    order = np.random.RandomState(seed).permutation(len(y))
    order = order[np.argsort(strata[order], kind="stable")]
    fold = np.empty(len(y), int)
    fold[order] = np.arange(len(y)) % n
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(n)]


def fit_predict(X, y, train, test, cand):
    k, C = cand
    k = k if k == "all" else min(k, X.shape[1])
    model = make_pipeline(SelectKBest(f_classif, k=k), LogisticRegression(C=C, max_iter=2000))
    model.fit(X[train], y[train])
    return model.decision_function(X[test])


def tune(X, y, plate, train):
    """Choose a candidate using the training samples only."""
    Xt, yt, pt = X[train], y[train], plate[train]
    results = []
    for cand in CANDIDATES:
        score = np.zeros(len(yt))
        for a, b in folds(yt, pt, 4, 0):
            score[b] = fit_predict(Xt, yt, a, b, cand)
        auc = within_plate_auc(yt, score, pt)
        results.append(0.5 if auc is None else auc)
    return CANDIDATES[int(np.argmax(results))]


def main(inp, out):
    X, y, plate = load(inp)
    aucs = []
    for repeat in range(10):
        # AUC is computed per test fold, so scores from different models are never compared.
        wins, pairs = 0.0, 0
        for train, test in folds(y, plate, 5, repeat + 1):
            score = fit_predict(X, y, train, test, tune(X, y, plate, train))
            auc = within_plate_auc(y[test], score, plate[test])
            if auc is not None:
                n = sum(
                    ((plate[test] == p) & (y[test] == 1)).sum() * ((plate[test] == p) & (y[test] == 0)).sum()
                    for p in np.unique(plate[test])
                )
                wins, pairs = wins + auc * n, pairs + n
        if pairs:
            aucs.append(wins / pairs)
    # No plate with both outcomes means genes cannot be separated from plate: report chance.
    result = float(np.mean(aucs)) if aucs else 0.5
    with open(out, "w") as f:
        json.dump({"auc": round(result, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
