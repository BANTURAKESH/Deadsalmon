"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predicts `outcome` from blood molecule levels and estimates the AUC on NEW people.
1. Infers which samples come from the same individual (features only, never the outcome).
2. Cross-validates with every inferred individual kept entirely in train or in test.
The model is a fixed, equal-weight average of three classifiers (nothing is tuned on the data).
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_BROAD = 5          # broad components (detection depth, batch-like) removed before matching
MATCH_Z = 3.0        # robust z-score of similarity above which samples are treated as one person
REPEATS = 5


def standardise(A):
    sd = A.std(0)
    return (A - A.mean(0)) / np.where(sd > 0, sd, 1)


def infer_individuals(X):
    n = len(X)
    present = X > 0
    count = np.maximum(present.sum(0), 1)
    mean = np.where(present, X, 0).sum(0) / count
    sd = np.sqrt(np.where(present, (X - mean) ** 2, 0).sum(0) / count)
    level = np.where(present, (X - mean) / np.where(sd > 0, sd, 1), 0)  # non-detect = average
    M = np.hstack([level, standardise(present.astype(float))])
    M -= M.mean(0)
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    k = min(N_BROAD, n // 10)
    R = M - (U[:, :k] * s[:k]) @ Vt[:k]
    R -= R.mean(1, keepdims=True)
    R /= np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-12)
    C = R @ R.T
    v = C[np.triu_indices(n, 1)]
    med = np.median(v)
    Z = (C - med) / max(np.median(np.abs(v - med)) * 1.4826, 1e-12)
    top = Z.max()
    D = top - Z
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    tree = linkage(squareform(np.maximum(D, 0), checks=False), "average")
    return fcluster(tree, top - MATCH_Z, "distance")


def cv_auc(X, y, groups):
    """Mean out-of-fold AUC over several fold assignments."""
    present = (X > 0).astype(float)
    A = np.hstack([X, present])
    per_class = [len(np.unique(groups[y == c])) for c in (0, 1)]
    folds = min(10, *per_class)
    if folds < 2:
        raise ValueError("need at least two individuals in each outcome class")
    aucs = []
    for seed in range(REPEATS):
        oof = np.zeros(len(y))
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        for tr, te in cv.split(A, y, groups):
            models = [
                make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=5000)),
                make_pipeline(SelectKBest(f_classif, k=min(50, A.shape[1])), StandardScaler(),
                              LogisticRegression(C=0.05, max_iter=5000)),
                ExtraTreesClassifier(200, min_samples_leaf=2, n_jobs=-1, random_state=seed),
            ]
            # columns constant in the training fold carry no information
            keep = np.ptp(A[tr], axis=0) > 0
            oof[te] = np.mean([m.fit(A[tr][:, keep], y[tr]).predict_proba(A[te][:, keep])[:, 1]
                               for m in models], axis=0)
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main(path_in, path_out):
    d = pd.read_csv(path_in)
    d = d[d["outcome"].notna()]
    X = d[[c for c in d.columns if c.startswith("feature_")]].fillna(0).to_numpy(float)
    y = d["outcome"].to_numpy().astype(int)
    groups = infer_individuals(X)
    auc = cv_auc(X, y, groups)
    print(f"{len(y)} samples, {len(np.unique(groups))} inferred individuals, AUC {auc:.3f}")
    with open(path_out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
