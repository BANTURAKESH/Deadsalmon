"""Estimate the AUC of a blood-chemistry classifier on new people.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no person column, but many rows are repeat samples of one person.
People are inferred from the features alone and never split between training
and test data. The model is fixed in advance: nothing is selected or tuned on
the full data, and every step that uses the outcome is fitted on training folds.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_FOLDS, N_REPEATS = 5, 6


def normalise(X):
    """Subtract each sample's median detected level; floor non-detects.

    Uses no outcomes. The per-feature floor is just a constant below all levels.
    """
    Z = np.where(X > 0, X, np.nan)
    keep = (X > 0).any(axis=0)
    Z = Z[:, keep]
    Z = Z - np.nanmedian(Z, axis=1, keepdims=True)
    return np.where(np.isnan(Z), np.nanmin(Z, axis=0) - 0.5, Z)


def infer_people(X, Z):
    """find_groups, joined with strong mutual nearest neighbours.

    The second rule removes the leading (batch-like) components first, so it can
    catch repeats the first missed. Wrongly merging two people is harmless here;
    missing a repeat is not.
    """
    n = len(Z)
    groups = np.asarray(find_groups(X).groups)
    A = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    A = A - (U[:, :5] * s[:5]) @ Vt[:5]
    C = np.corrcoef(A)
    off = C[np.triu_indices(n, 1)]
    mid = np.median(off)
    spread = 1.4826 * np.median(np.abs(off - mid))
    np.fill_diagonal(C, -np.inf)
    nn = C.argmax(1)
    i = np.arange(n)
    link = (nn[nn] == i) & (C[i, nn] > mid + 3 * spread)
    first = pd.Series(i).groupby(groups).transform("first").to_numpy()
    rows = np.r_[i, i[link]]
    cols = np.r_[first, nn[link]]
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def models(seed, p):
    return [
        make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=500)),
        make_pipeline(StandardScaler(), SelectKBest(f_classif, k=min(50, p)),
                      LogisticRegression(C=1e-2, max_iter=500)),
        ExtraTreesClassifier(200, min_samples_leaf=3, random_state=seed),
    ]


def main(inp, out):
    d = pd.read_csv(inp)
    y = d["outcome"].to_numpy(int)
    X = d[[c for c in d.columns if c.startswith("feature_")]].fillna(0).to_numpy(float)
    Z = normalise(X)
    people = infer_people(X, Z)
    aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(Z, y, people):
            if len(set(y[te])) < 2 or len(set(y[tr])) < 2:
                continue
            score = np.zeros(len(te))
            for m in models(seed, Z.shape[1]):
                score += rankdata(m.fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1])
            aucs.append(roc_auc_score(y[te], score))
    auc = float(np.mean(aucs))
    with open(out, "w") as f:
        json.dump({"auc": auc}, f)
    print(f"auc={auc:.4f} rows={len(y)} inferred_people={people.max() + 1}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
