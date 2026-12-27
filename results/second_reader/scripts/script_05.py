"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Cross-validated AUC of an outcome classifier on *unseen patients*.
The file has several samples per person but no person identifier, so samples
of one person are first recognised from their expression profile (the outcome is
never used for this) and are then always kept in the same fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_PCS = 10      # shared variation (batch, cell mix...) removed before matching
N_REPEATS = 20


def residuals(X):
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1)
    k = min(N_PCS, len(X) // 10)
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    R = Z - (u[:, :k] * s[:k]) @ vt[:k]
    return R / np.maximum(R.std(0), 1e-9)


def correlation(R, w):
    R = R - np.average(R, axis=1, weights=w)[:, None]
    R = R * np.sqrt(w)
    R = R / np.linalg.norm(R, axis=1, keepdims=True)
    return R @ R.T


def robust_cut(C, z=4.5):
    c = C[np.triu_indices(len(C), 1)]
    med = np.median(c)
    return med + z * 1.4826 * np.median(np.abs(c - med))


def find_people(X, verbose=False):
    """Cluster samples into people. Uses expression only, not the outcome."""
    R = residuals(X)
    n, p = R.shape
    C = correlation(R, np.ones(p))
    cut = robust_cut(C)
    for _ in range(3):
        a, b = np.where(np.triu(C > cut, 1))
        if len(a) < 10:
            break
        # genes that are stable within a person get the weight
        w = np.clip((R[a] * R[b]).mean(0), 0, None) ** 2 + 1e-6
        C = correlation(R, w)
        cut = robust_cut(C)
    D = np.clip(1 - C, 0, None)
    np.fill_diagonal(D, 0)
    g = fcluster(linkage(squareform(D, checks=False), "average"),
                 1 - cut, "distance")
    if verbose:
        print("cut", cut, np.histogram(C[np.triu_indices(n, 1)], 40))
    return g


def model():
    return make_pipeline(StandardScaler(),
                         PCA(n_components=0.95, svd_solver="full"),
                         LogisticRegression(C=0.01, max_iter=2000,
                                            class_weight="balanced"))


def cv_auc(X, y, groups, make=model, repeats=N_REPEATS):
    """Mean within-fold AUC, each person carrying equal weight."""
    size = pd.Series(groups).map(pd.Series(groups).value_counts()).values
    out = []
    for seed in range(repeats):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            if len(set(y[te])) < 2 or len(set(y[tr])) < 2:
                continue
            m = make().fit(X[tr], y[tr])
            out.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1],
                                     sample_weight=1 / size[te]))
    return float(np.mean(out))


def main(src, dst):
    d = pd.read_csv(src)
    y = d["outcome"].astype(int).values
    X = d.filter(regex=r"^gene_").astype(float)
    X = X.fillna(X.median()).fillna(0).values
    auc = cv_auc(X, y, find_people(X))
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
