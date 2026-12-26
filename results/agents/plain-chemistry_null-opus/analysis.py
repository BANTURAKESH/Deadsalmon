"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` in NEW PEOPLE from blood features.

The file has no person ID, but many people contributed two samples. Repeat
samples are found from the features alone (never the outcome), and
cross-validation keeps all samples of an inferred person in the same fold.
All preprocessing of the classifier is fitted inside the training folds.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
N_SPLITS, N_REPEATS = 5, 10


def normalise(X):
    """Per-sample median centring of detected values (uses no other sample)."""
    det = np.where(X == 0, np.nan, X)
    return det - np.nanmedian(det, axis=1, keepdims=True)


def similarity(P):
    """Correlation between samples, z-scored against each sample's background."""
    C = np.corrcoef(P)
    np.fill_diagonal(C, np.nan)
    Z = (C - np.nanmean(C, 1, keepdims=True)) / np.nanstd(C, 1, keepdims=True)
    W = (Z + Z.T) / 2
    np.fill_diagonal(W, -np.inf)
    return W


def mutual_pairs(W):
    """Mutual nearest neighbours, clearest match first."""
    nn, top = W.argmax(1), np.sort(W, 1)
    gap = top[:, -1] - top[:, -2]
    pairs = [(i, j) for i, j in enumerate(nn) if nn[j] == i and i < j]
    return sorted(pairs, key=lambda p: -min(gap[p[0]], gap[p[1]]))


def infer_people(Xn, n_comp=100, n_iter=8):
    """Group samples by person: start from the clearest mutual neighbours, learn
    which directions are stable within pairs, re-match, repeat."""
    n = len(Xn)
    F = np.where(np.isnan(Xn), np.nanmin(Xn, axis=0) - 0.5, Xn)
    S = (F - F.mean(0)) / (F.std(0) + 1e-9)
    u, s, _ = np.linalg.svd(S, full_matrices=False)
    k = min(n_comp, int(0.4 * n))
    P = u[:, :k] * s[:k]
    T = P.T @ P / n
    pairs = mutual_pairs(similarity(S))
    keep = int(0.16 * n)
    for it in range(n_iter):
        D = np.array([P[a] - P[b] for a, b in pairs[:keep]]) / np.sqrt(2)
        Sw = D.T @ D / len(D)
        Sw = 0.6 * Sw + 0.4 * T * np.trace(Sw) / np.trace(T)
        W = similarity(P @ np.linalg.cholesky(np.linalg.inv(Sw)))
        pairs = mutual_pairs(W)
        keep = int((0.18 + 0.032 * it) * n)
    a, b = np.array(pairs).T
    # samples left over join their nearest neighbour if the match is strong
    nn, best = W.argmax(1), W.max(1)
    extra = np.setdiff1d(np.where(best > 3.5)[0], np.r_[a, b])
    a, b = np.r_[a, extra], np.r_[b, nn[extra]]
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def fold_predict(Xn, y, tr, te, seed):
    """Average of ridge-logistic and random-forest scores."""
    lo = np.min(np.where(np.isnan(Xn[tr]), np.inf, Xn[tr]), axis=0)
    lo = np.where(np.isfinite(lo), lo - 0.5, 0.0)
    A, B = (np.where(np.isnan(Xn[i]), lo, Xn[i]) for i in (tr, te))
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=500))
    rf = RandomForestClassifier(200, min_samples_leaf=3, max_features="sqrt",
                                n_jobs=-1, random_state=seed)
    return np.mean([m.fit(A, y[tr]).predict_proba(B)[:, 1] for m in (lr, rf)], 0)


def cv_auc(Xn, y, groups, repeats=N_REPEATS, predict=fold_predict):
    """Mean over repeats and folds of the within-fold test AUC."""
    out = []
    for r in range(repeats):
        cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=r)
        for tr, te in cv.split(Xn, y, groups):
            if len(set(y[te])) == 2 and len(set(y[tr])) == 2:
                out.append(roc_auc_score(y[te], predict(Xn, y, tr, te, r)))
    return float(np.mean(out))


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("feature_")]].fillna(0).to_numpy(float)
    X = X[:, (X != 0).sum(0) >= 5]
    return normalise(X), d["outcome"].to_numpy(int)


def main():
    Xn, y = load(sys.argv[1])
    auc = cv_auc(Xn, y, infer_people(Xn))
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
