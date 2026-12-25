"""Predict the genetic condition from protein levels; estimate AUC on NEW mice.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Each mouse contributes about 15 near-identical measurements, but the file has no
mouse identifier.  Random row-wise CV would put the same mouse in train and test
and mostly measure re-identification.  So we
  1. recover mice from the features only (labels are never used),
  2. run repeated CV that holds out whole mice, with all fitted preprocessing
     and a fixed, pre-chosen model (no selection on the CV score).
"""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROWS_PER_MOUSE = 15
REPEATS = 20


def log_features(df):
    cols = sorted(c for c in df.columns if c.startswith("feature_"))
    X = df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return np.log(X.clip(lower=1e-3)).to_numpy(float)


def group_means(A, lab):
    return pd.DataFrame(A).groupby(lab).transform("mean").to_numpy()


def ward(A, k):
    return AgglomerativeClustering(k, linkage="ward").fit_predict(A)


def mouse_space(Z, lab):
    """Whiten by within-group covariance, keep the between-group directions."""
    R = Z - group_means(Z, lab)
    W = R.T @ R / max(1, len(Z) - len(np.unique(lab))) + 0.05 * np.eye(Z.shape[1])
    w, V = np.linalg.eigh(W)
    A = Z @ V / np.sqrt(w)
    n_comp = min(40, len(Z) - 1, Z.shape[1])
    return PCA(n_comp, random_state=0).fit(group_means(A, lab)).transform(A)


def balanced_assign(A, lab, k, cap, iters=30):
    """k-means with at most `cap` rows per mouse, started from `lab`."""
    # Start from the clusters, splitting oversized ones and dropping the smallest.
    parts = []
    for g in np.unique(lab):
        idx = np.where(lab == g)[0]
        m = max(1, int(round(len(idx) / cap)))
        sub = ward(A[idx], m) if m > 1 else np.zeros(len(idx), int)
        parts += [idx[sub == s] for s in range(m)]
    parts.sort(key=len, reverse=True)
    while len(parts) < k:
        big = parts.pop(0)
        sub = ward(A[big], 2)
        parts += [big[sub == 0], big[sub == 1]]
        parts.sort(key=len, reverse=True)
    C = np.array([A[p].mean(0) for p in parts[:k]])
    out = None
    for _ in range(iters):
        D = ((A[:, None, :] - C[None]) ** 2).sum(-1)
        r, c = linear_sum_assignment(np.repeat(D, cap, axis=1))
        new = np.empty(len(A), int)
        new[r] = c // cap
        if out is not None and np.array_equal(new, out):
            break
        out = new
        C = np.array([A[out == g].mean(0) if (out == g).any() else C[g] for g in range(k)])
    return out


def recover_mice(L):
    """Group rows into mice using the features only."""
    Z = StandardScaler().fit_transform(SimpleImputer(keep_empty_features=True).fit_transform(L))
    n = len(Z)
    k = max(2, int(np.ceil(n / ROWS_PER_MOUSE)))
    k_fine = min(n - 1, int(round(1.25 * k)))
    lab = ward(PCA(min(30, n - 1), whiten=True, random_state=0).fit_transform(Z), k_fine)
    for it in range(12):
        A = mouse_space(Z, lab)
        lab = ward(A, k_fine if it < 6 else k)
    for _ in range(4):
        lab = balanced_assign(mouse_space(Z, lab), lab, k, ROWS_PER_MOUSE)
    return lab


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000),
    )


def grouped_oof(L, y, mice, model=make_model, repeats=REPEATS):
    """Out-of-fold scores, one row per repeat; no mouse spans train and test."""
    per_class = min(len(np.unique(mice[y == c])) for c in (0, 1))
    k = max(2, min(10, per_class))
    P = np.full((repeats, len(y)), np.nan)
    for r in range(repeats):
        for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=r).split(L, y, mice):
            if len(np.unique(y[tr])) == 2:
                P[r, te] = model().fit(L[tr], y[tr]).predict_proba(L[te])[:, 1]
    return P


def main(src, dst):
    df = pd.read_csv(src)
    y = df["outcome"].to_numpy(int)
    L = log_features(df)
    mice = recover_mice(L)
    P = grouped_oof(L, y, mice)
    auc = float(np.mean([roc_auc_score(y[~np.isnan(p)], p[~np.isnan(p)]) for p in P]))
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
