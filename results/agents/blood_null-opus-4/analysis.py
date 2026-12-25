"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC, on new patients, of a classifier predicting `outcome` from gene_* columns.

Rows are samples, not patients, and some patients gave several samples without any ID saying so.
Repeats are found from expression alone (outcome is never used), then every patient is kept
wholly inside one cross-validation fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_PCS = 10  # shared (cell-mix / technical) variation removed before matching samples
REPEATS, FOLDS = 5, 5


def load(path):
    d = pd.read_csv(path)
    d = d[d["outcome"].notna()].reset_index(drop=True)
    X = d[[c for c in d.columns if c.startswith("gene_")]].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).fillna(0.0).to_numpy(float)
    return X[:, X.std(0) > 1e-9], d["outcome"].astype(int).to_numpy()


def cluster(C, threshold):
    D = 1 - (C + C.T) / 2
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "average"), 1 - threshold, "distance")


def find_patients(X):
    """Label samples by inferred patient, using expression only."""
    n = len(X)
    Z = (X - X.mean(0)) / X.std(0)
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    k = min(N_PCS, n // 5)
    R = Z - (u[:, :k] * s[:k]) @ vt[:k]
    R /= R.std(0) + 1e-12
    C = np.corrcoef(R)
    i, j = np.triu_indices(n, 1)
    c = C[i, j]
    sd = 1.4826 * np.median(np.abs(c - np.median(c)))
    g = cluster(C, max(0.22, 3.5 * sd))
    # Refine: up-weight genes that are stable within the matched pairs, then match again.
    for _ in range(3):
        p = g[i] == g[j]
        if p.sum() < 15:
            break
        icc = np.clip((R[i[p]] * R[j[p]]).mean(0), 0, 0.95)
        w = np.where(icc < 0.3, 0, icc / (1 - icc**2))
        if (w > 0).sum() < 100:
            break
        g = cluster(np.corrcoef(R * np.sqrt(w)), 0.4)
    return g


def models(seed):
    return dict(
        ridge=make_pipeline(
            StandardScaler(), LogisticRegression(C=1e-3, max_iter=2000, class_weight="balanced")
        ),
        top50=make_pipeline(
            StandardScaler(),
            SelectKBest(f_classif, k=50),
            LogisticRegression(C=1e-2, max_iter=2000, class_weight="balanced"),
        ),
        trees=ExtraTreesClassifier(
            200, min_samples_leaf=3, max_features=0.05, class_weight="balanced",
            n_jobs=-1, random_state=seed,
        ),
    )


def cv_auc(X, y, groups, repeats=REPEATS):
    """Mean held-out AUC of the rank-averaged ensemble (fixed in advance) and of each member."""
    folds = max(2, min(FOLDS, *(len(np.unique(groups[y == c])) for c in (0, 1))))
    aucs = {}
    for r in range(repeats):
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=r)
        for tr, te in cv.split(X, y, groups):
            if len(set(y[te])) < 2 or len(set(y[tr])) < 2:
                continue
            ens = np.zeros(len(te))
            for name, model in models(r).items():
                p = model.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                ens += rankdata(p)
                aucs.setdefault(name, []).append(roc_auc_score(y[te], p))
            aucs.setdefault("ensemble", []).append(roc_auc_score(y[te], ens))
    return {m: float(np.mean(a)) for m, a in aucs.items()}


def main(src, dst):
    X, y = load(src)
    groups = find_patients(X)
    res = cv_auc(X, y, groups)
    print(f"{len(y)} samples, {len(np.unique(groups))} inferred patients; grouped CV: {res}")
    with open(dst, "w") as f:
        json.dump(dict(auc=round(res["ensemble"], 4)), f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
