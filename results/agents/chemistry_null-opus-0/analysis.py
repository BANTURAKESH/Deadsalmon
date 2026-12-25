#!/usr/bin/env python3
"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` in people the model has never seen.
The file holds repeat samples of the same person that are not labelled as such.
Repeats are inferred from the features alone (never from the outcome) and each
person's samples are kept in one cross-validation fold.
"""
import json
import os
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("feature_")]].to_numpy(float)
    return np.nan_to_num(X), d["outcome"].to_numpy(int)


def standardize(M):
    M = M[:, M.std(0) > 0]
    return (M - M.mean(0)) / M.std(0)


def similarity(M, k):
    """Sample correlation after removing k dominant (technical) components,
    z-scored against each sample's own distribution of similarities."""
    U, s, V = np.linalg.svd(M, full_matrices=False)
    C = np.corrcoef(M - (U[:, :k] * s[:k]) @ V[:k])
    np.fill_diagonal(C, np.nan)
    m, sd = np.nanmean(C, 1), np.nanstd(C, 1)
    Z = ((C - m[:, None]) / sd[:, None] + (C - m) / sd) / 2
    np.fill_diagonal(Z, -np.inf)
    return Z


def nearest(X):
    """Closest other sample under two similarity measures."""
    S = standardize(X)
    raw = [similarity(S, k) for k in (4, 6, 10)]
    presence = similarity(standardize((X == 0).astype(float)), 6)
    return [sum(raw).argmax(1), (raw[1] + presence).argmax(1)]


def infer_groups(X):
    """Link every sample to its nearest neighbours. Deliberately generous:
    merging two strangers does little harm, splitting one person leaks."""
    n = len(X)
    A = np.zeros((n, n))
    for nn in nearest(X):
        A[np.arange(n), nn] = 1
    return connected_components(A, directed=False)[1]


def models(seed):
    return [
        make_pipeline(StandardScaler(), SVC(C=1.0)),
        make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=500)),
        LGBMClassifier(n_estimators=100, num_leaves=7, learning_rate=0.05,
                       colsample_bytree=0.2, subsample=0.8, subsample_freq=1,
                       random_state=seed, n_jobs=2, verbose=-1),
    ]


def cv_auc(X, y, groups, repeats=8, folds=5):
    """Mean within-fold AUC of the rank-averaged models, plus summed ranks."""
    aucs, scores = [], np.zeros(len(y))
    for seed in range(repeats):
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            p = np.zeros(len(te))
            for m in models(seed):
                m.fit(X[tr], y[tr])
                s = (m.decision_function(X[te]) if hasattr(m, "decision_function")
                     else m.predict_proba(X[te])[:, 1])
                p += rankdata(s) / len(te)
            scores[te] += p
            if len(set(y[te])) == 2:
                aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(aucs)), scores


def main(src, dst):
    X, y = load(src)
    auc, _ = cv_auc(X, y, infer_groups(X))
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
