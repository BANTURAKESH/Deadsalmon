"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Cross-validated AUC for `outcome` on new people. Samples from the same person
are not labelled, so they are inferred from the features alone (never from the
outcome) and always kept in the same fold.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
N_REPEATS, N_FOLDS = 5, 5


def infer_people(X):
    """Group samples that look like the same person.

    A person's own chemistry shows up as high similarity in detection pattern
    and levels once broad structure (run depth, leading components) is removed.
    Each sample is linked to its nearest neighbour, plus any very similar one.
    Every sample therefore gets a partner: linking strangers costs little,
    while missing a real pair would leak.
    """
    n = len(X)
    D = X > 0
    B = (D - D.mean(0)) / (D.std(0) + 1e-9)
    L = np.where(D, X, np.nan)
    Z = (L - np.nanmean(L, 0)) / (np.nanstd(L, 0) + 1e-9)
    Z = np.nan_to_num(Z - np.nanmedian(Z, 1, keepdims=True))
    M = np.hstack([B, Z])
    M = M - M.mean(0)
    U = np.linalg.svd(M, full_matrices=False)[0]
    ks = [k for k in range(3, 13) if k < n - 2]
    A = np.zeros((n, n))
    for k in ks:
        S = np.corrcoef(M - U[:, :k] @ (U[:, :k].T @ M))
        np.fill_diagonal(S, np.nan)
        m, sd = np.nanmean(S, 1), np.nanstd(S, 1)
        A += ((S - m[:, None]) / sd[:, None] + (S - m) / sd) / 2 / len(ks)
    np.fill_diagonal(A, -np.inf)
    i, j = np.where(A > norm.isf(0.1 / (n * (n - 1) / 2)))
    i = np.concatenate([i, np.arange(n)])
    j = np.concatenate([j, A.argmax(1)])
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def fit_predict(Xtr, ytr, Xte, seed):
    """Average rank of three fixed models: dense linear, sparse linear, trees."""
    models = [
        make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=500)),
        make_pipeline(StandardScaler(), SelectKBest(f_classif, k=min(20, Xtr.shape[1])),
                      LogisticRegression(C=0.1, max_iter=500)),
        ExtraTreesClassifier(200, min_samples_leaf=3, max_features=0.05,
                             n_jobs=2, random_state=seed),
    ]
    return sum(rankdata(m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]) for m in models)


def estimate_auc(X, y, groups):
    aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) == 2 and len(np.unique(y[tr])) == 2:
                aucs.append(roc_auc_score(y[te], fit_predict(X[tr], y[tr], X[te], seed)))
    return float(np.mean(aucs))


def load(path):
    df = pd.read_csv(path)
    X = df[[c for c in df.columns if c.startswith("feature_")]].fillna(0).to_numpy(float)
    return X[:, X.std(0) > 0], df["outcome"].to_numpy(int)


def main():
    X, y = load(sys.argv[1])
    groups = infer_people(X)
    auc = estimate_auc(X, y, groups)
    print(f"{len(y)} samples, {groups.max() + 1} inferred groups, AUC {auc:.3f}")
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
