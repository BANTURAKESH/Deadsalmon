"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predict `outcome` from protein levels and estimate AUC on NEW MICE.

The rows are repeated measurements (about 15 per mouse) but the file has no
mouse id. Random row-wise CV would therefore put the same mouse in train and
test. Mice are first recovered from the features alone (outcome is never used),
then every split keeps all rows of a mouse on one side.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROWS_PER_MOUSE = 15  # inferred: replicate structure and missing-value counts
N_REPEATS = 20


def safe_log(a):
    return np.log(np.clip(a, 1e-3, None))


def recover_mice(X):
    """Cluster rows into mice, using features only."""
    Z = safe_log(X.fillna(X.median()).to_numpy())
    Z = np.clip(StandardScaler().fit_transform(Z), -5, 5)
    Z = np.unique(Z, axis=1)  # drop duplicated proteins
    n = len(Z)
    # Start from fine, pure clusters; learn the within-mouse noise covariance,
    # whiten by it, and recluster at the clearest gap in merge heights.
    groups = fcluster(linkage(Z, "ward"), max(2, n // 8), "maxclust")
    for _ in range(10):
        R = Z - pd.DataFrame(Z).groupby(groups).transform("mean").to_numpy()
        S = R.T @ R / max(1, n - len(np.unique(groups)))
        S = 0.95 * S + 0.05 * np.eye(len(S)) * np.trace(S) / len(S)
        w, V = np.linalg.eigh(S)
        T = Z @ V / np.sqrt(w)
        L = linkage(T, "ward")
        ks = np.arange(max(2, int(0.8 * n / ROWS_PER_MOUSE)),
                       max(3, int(1.25 * n / ROWS_PER_MOUSE)))
        h = L[:, 2]  # h[n-k] is the merge that takes k clusters to k-1
        k = int(ks[np.argmax(h[n - ks] / h[n - ks - 1])])
        groups = fcluster(L, k, "maxclust")
    # Fragments smaller than a mouse may be split mice: attach each to its
    # nearest cluster. Merging two mice only costs power; splitting one leaks.
    while True:
        ids, sizes = np.unique(groups, return_counts=True)
        if sizes.min() >= ROWS_PER_MOUSE or len(ids) <= 10:
            break
        small = ids[np.argmin(sizes)]
        others = ids[ids != small]
        C = np.array([T[groups == g].mean(0) for g in others])
        c = T[groups == small].mean(0)
        groups[groups == small] = others[np.argmin(((C - c) ** 2).sum(1))]
    return groups


def make_model(clf=None):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        FunctionTransformer(safe_log),
        StandardScaler(),
        clf if clf is not None else LogisticRegression(C=0.01, max_iter=2000),
    )


def grouped_auc(X, y, groups, model_fn=make_model, repeats=N_REPEATS):
    """Mean AUC within held-out folds, all rows of a mouse held out together."""
    out = []
    for seed in range(repeats):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            m = model_fn().fit(X[tr], y[tr])
            out.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(out))


def main(src, dst):
    warnings.filterwarnings("ignore")
    d = pd.read_csv(src)
    X = d[[c for c in d.columns if c.startswith("feature_")]].astype(float)
    y = d["outcome"].to_numpy().astype(int)
    groups = recover_mice(X)
    auc = grouped_auc(X.to_numpy(), y, groups)
    with open(dst, "w") as f:
        json.dump({"auc": auc}, f)
    print(f"{len(np.unique(groups))} mouse groups, AUC on unseen mice {auc:.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
