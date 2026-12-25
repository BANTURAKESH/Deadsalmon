"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Cross-validated AUC for predicting `outcome` from gene_* columns in NEW patients.

The data have several samples per patient but no patient column. Samples of one
patient share an expression profile, so patients are recovered by clustering
sample-sample correlations (outcome is not used), and every CV split, inner and
outer, keeps a patient's samples together. Splitting by row instead lets the
model recognise patients and gives a meaningless AUC near 1.

Model: genes ranked by t-statistic on patient means; score = t-weighted sum of
the top k standardised genes. Ranking, scaling and the choice of k all happen
inside the training patients of each outer fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedGroupKFold

KS = (1, 2, 5, 10, 20, 50, 100, 500, 2000)
OUTER_REPEATS, INNER_REPEATS, FOLDS = 20, 3, 5


def load(path):
    df = pd.read_csv(path)
    X = df[[c for c in df.columns if c.startswith("gene_")]].to_numpy(float)
    if np.isnan(X).any():
        X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    return X, df["outcome"].to_numpy(int)


def find_patients(X):
    """Label samples by patient: average-linkage clusters of correlated profiles."""
    sd = X.std(0)
    Z = (X - X.mean(0))[:, sd > 0] / sd[sd > 0]
    C = np.corrcoef(Z)
    v = C[np.triu_indices(len(C), 1)]
    med = np.median(v)
    noise = 1.4826 * np.median(np.abs(v - med))
    cut = min(med + 6 * noise, 0.5)
    D = np.clip(1 - C, 0, None)
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "average"), 1 - cut, "distance")


def auc(y, s):
    n1 = y.sum()
    n0 = len(y) - n1
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fit_scores(X, y, g, Xte):
    """Fit on training samples; return test scores, one column per k in KS."""
    # one row per patient (per outcome, should a patient ever have both)
    _, unit = np.unique(2 * g + y, return_inverse=True)
    n = np.bincount(unit)
    A = np.zeros((len(n), len(y)))
    A[unit, np.arange(len(y))] = 1 / n[unit]
    P, yp = A @ X, np.round(A @ y).astype(int)
    a, b = P[yp == 1], P[yp == 0]
    dof = max(len(P) - 2, 1)
    s2 = (((a - a.mean(0)) ** 2).sum(0) + ((b - b.mean(0)) ** 2).sum(0)) / dof
    t = (a.mean(0) - b.mean(0)) / np.sqrt(s2 * (1 / len(a) + 1 / len(b)) + 1e-12)
    order = np.argsort(-np.abs(t), kind="stable")
    sd = X.std(0) + 1e-9
    contrib = ((Xte - X.mean(0)) / sd * t)[:, order]
    cum = np.cumsum(contrib, axis=1)
    return cum[:, [min(k, X.shape[1]) - 1 for k in KS]]


def splits(X, y, g, seed):
    k = min(FOLDS, *(len(np.unique(g[y == c])) for c in (0, 1)))
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, g):
        if len(np.unique(y[te])) == 2 and len(np.unique(y[tr])) == 2:
            yield tr, te


def nested_cv(X, y, g, repeats=OUTER_REPEATS):
    """Mean outer-fold AUC, plus each sample's mean out-of-fold score and chosen ks."""
    aucs, chosen, oof = [], [], np.zeros((repeats, len(y))) * np.nan
    for r in range(repeats):
        for tr, te in splits(X, y, g, r):
            Xt, yt, gt = X[tr], y[tr], g[tr]
            inner = []
            for q in range(INNER_REPEATS):
                for a, b in splits(Xt, yt, gt, 1000 + q):
                    S = fit_scores(Xt[a], yt[a], gt[a], Xt[b])
                    inner.append([auc(yt[b], s) for s in S.T])
            best = int(np.argmax(np.mean(inner, axis=0)))
            s = fit_scores(Xt, yt, gt, X[te])[:, best]
            aucs.append(auc(y[te], s))
            chosen.append(KS[best])
            oof[r, te] = rankdata(s) / len(s)
    return float(np.mean(aucs)), np.nanmean(oof, axis=0), chosen


def main():
    X, y = load(sys.argv[1])
    g = find_patients(X)
    value, _, _ = nested_cv(X, y, g)
    print(f"{len(y)} samples, {len(np.unique(g))} patients, AUC {value:.3f}")
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(value, 4)}, f)


if __name__ == "__main__":
    main()
