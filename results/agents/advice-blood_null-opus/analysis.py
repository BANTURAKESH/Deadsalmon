"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

1. Infer which samples come from the same person, from expression only (never the outcome).
2. Nested, person-grouped, repeated cross-validation. Scaling, gene selection and tuning are
   fitted on training people only. Each person has total weight 1 in fitting and in the AUC.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
GRID = [(k, c) for k in (50, 2000) for c in (0.01, 0.1, 1.0)]  # genes kept, C (relative)


def cluster(W, threshold):
    C = np.corrcoef(W)
    D = np.clip(1 - (C + C.T) / 2, 0, 2)
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "average"), 1 - threshold, "distance")


def group_mean(Z, g):
    return pd.DataFrame(Z).groupby(g).transform("mean").values


def find_people(X, n_factors=10, first=0.20, final=0.40, rounds=2):
    """Remove shared (technical / cell-mix) factors, link samples that still correlate, then
    re-weight genes by how stable they are within a person and link again."""
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    U, S, V = np.linalg.svd(Z, full_matrices=False)
    g = first_g = cluster(Z - (U[:, :n_factors] * S[:n_factors]) @ V[:n_factors], first)
    for _ in range(rounds):
        df = len(Z) - len(set(g))
        if df < 20:  # too few repeats to learn within-person variation from
            break
        W = Z - group_mean(Z, g)
        v = np.linalg.svd(W, full_matrices=False)[2][:12]
        R = Z - (Z @ v.T) @ v
        within = ((R - group_mean(R, g)) ** 2).sum(0) / df
        icc = np.clip(1 - within / (R.var(0) + 1e-9), 0, 1)
        g = cluster((R - R.mean(0)) * np.sqrt(icc / (within + 0.05)), final)
    # union of both passes: a missed link leaks, an extra link costs almost nothing
    g = g.copy()
    for k in set(first_g):
        linked = np.unique(g[first_g == k])
        g[np.isin(g, linked)] = linked[0]
    return np.unique(g, return_inverse=True)[1]


def person_weights(g):
    return 1.0 / np.bincount(g)[g]


def fit_predict(Xa, ya, wa, Xb, grid):
    """Scores for Xb for each (k, C) in grid, everything fitted on Xa."""
    mu = np.average(Xa, axis=0, weights=wa)
    sd = np.sqrt(np.average((Xa - mu) ** 2, axis=0, weights=wa)) + 1e-9
    A, B = (Xa - mu) / sd, (Xb - mu) / sd
    p, q = ya == 1, ya == 0
    t = np.abs(np.average(A[p], axis=0, weights=wa[p]) - np.average(A[q], axis=0, weights=wa[q]))
    order = np.argsort(-t)
    out, rot = [], {}
    for k, c in grid:
        if k not in rot:
            s = order[:k]
            V = np.linalg.svd(A[:, s], full_matrices=False)[2]
            scale = np.sqrt(len(s))
            rot[k] = (A[:, s] @ V.T / scale, B[:, s] @ V.T / scale)
        a, b = rot[k]
        m = LogisticRegression(C=c, max_iter=500, class_weight="balanced")
        out.append(m.fit(a, ya, sample_weight=wa).decision_function(b))
    return out


def folds(y, g, k, seed):
    return [(a, b) for a, b in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(y, y, g)
            if len(set(y[a])) == 2 and len(set(y[b])) == 2]


def nested_auc(X, y, g, repeats=10, k_out=5, k_in=4):
    w, aucs = person_weights(g), []
    for r in range(repeats):
        for a, b in folds(y, g, k_out, r):
            score = np.zeros(len(GRID))
            for c, d in folds(y[a], g[a], k_in, 100 + r):
                P = fit_predict(X[a][c], y[a][c], w[a][c], X[a][d], GRID)
                score += [roc_auc_score(y[a][d], p, sample_weight=w[a][d]) for p in P]
            p = fit_predict(X[a], y[a], w[a], X[b], [GRID[int(np.argmax(score))]])[0]
            aucs.append(roc_auc_score(y[b], p, sample_weight=w[b]))
    return float(np.mean(aucs)), aucs


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("gene_")]].astype(float)
    return X.fillna(X.median()).values, d["outcome"].astype(int).values


if __name__ == "__main__":
    X, y = load(sys.argv[1])
    g = find_people(X)
    auc, _ = nested_auc(X, y, g)
    print(f"{len(y)} samples, {len(set(g))} inferred people, AUC {auc:.3f}")
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
