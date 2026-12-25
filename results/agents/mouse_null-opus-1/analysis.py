"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` in mice the model has never seen.

Rows are repeated measurements (15 per mouse) but the file has no mouse ID, so
rows of one mouse would land in both train and test under ordinary CV. We
recover the mice from the protein values and missing-value patterns (`outcome`
is never used for this), then keep every mouse whole in cross-validation.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPS = 15  # measurements per mouse


def load(path):
    d = pd.read_csv(path)
    f = sorted(c for c in d.columns if c.startswith("feature_"))
    return np.log(d[f].clip(lower=1e-3)).to_numpy(float), d["outcome"].to_numpy(int)


def _ward(W, k):
    return AgglomerativeClustering(k, linkage="ward").fit_predict(W)


def _cluster(Z, miss, k):
    """Alternate clustering with whitening by the within-cluster scatter."""
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    r = min(40, int((S > 1e-8).sum()))
    W = np.hstack([U[:, :r] * np.sqrt(len(Z)), 3 * miss])
    lab = _ward(W, k)
    for _ in range(15):
        R = Z.copy()
        for c in np.unique(lab):
            R[lab == c] -= np.median(Z[lab == c], axis=0)
        n = np.linalg.norm(R, axis=1)
        R = R[n <= np.quantile(n, 0.97)]
        C = R.T @ R / len(R)
        C = 0.9 * C + 0.1 * np.trace(C) / len(C) * np.eye(len(C))
        w, V = np.linalg.eigh(C)
        W = np.hstack([Z @ (V / np.sqrt(w)), 3 * miss])
        new = _ward(W, k)
        if np.array_equal(new, lab):
            break
        lab = new
    return lab, W


def recover_mice(X):
    M = np.isnan(X)
    L = np.where(M, np.nanmedian(X, axis=0), X)
    Z = (L - L.mean(0)) / np.maximum(L.std(0), 1e-9)
    miss = M[:, M.mean(0) > 0.01].astype(float)
    k0 = max(2, round(len(X) / REPS))
    best = None
    for k in range(k0, int(k0 * 1.1) + 1):
        lab, W = _cluster(Z, miss, k)
        exact = int((np.bincount(lab) == REPS).sum())
        if best is None or exact > best[0]:
            best = (exact, lab, W)
    _, lab, W = best
    # Re-attach fragments, smallest first, to the nearest incomplete cluster:
    # a mouse split over two groups would leak, two merged mice do no harm.
    while True:
        ids, size = np.unique(lab, return_counts=True)
        frag = ids[size < REPS]
        if len(frag) == 0 or len(ids) <= 2:
            break
        c = min(frag, key=lambda i: size[ids == i][0])
        n = size[ids == c][0]
        others = [i for i, s in zip(ids, size) if i != c and 0 < s % REPS <= REPS - n]
        others = others or [i for i in ids if i != c]
        m = np.median(W[lab == c], axis=0)
        near = min(others, key=lambda i: np.linalg.norm(np.median(W[lab == i], axis=0) - m))
        lab[lab == c] = near
    return np.unique(lab, return_inverse=True)[1]


def model():
    # Fixed in advance (not tuned on the CV score): strongly regularised, as
    # the effective sample size is the number of mice.
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))


def grouped_auc(X, y, g, repeats=10, folds=5, make=model):
    """Mean over folds of the measurement-level AUC in held-out mice."""
    a = []
    for s in range(repeats):
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=s)
        for tr, te in cv.split(X, y, g):
            if len(set(y[te])) == 2 and len(set(y[tr])) == 2:
                p = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                a.append(roc_auc_score(y[te], p))
    return float(np.mean(a))


if __name__ == "__main__":
    X, y = load(sys.argv[1])
    auc = grouped_auc(X, y, recover_mice(X))
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": auc}, fh)
