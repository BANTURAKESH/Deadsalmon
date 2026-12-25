"""Predict `outcome` from acoustic features; estimate AUC on NEW PATIENTS.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The rows are recordings, not patients: the same people were recorded about three
times each, and the file has no patient identifier. Ordinary row-wise
cross-validation therefore tests on people already seen in training and reports
voice *recognition* as if it were diagnosis. This script
  1. links recordings of the same person from the features alone (never `outcome`),
  2. cross-validates with every linked group kept entirely on one side of the split.
Groups are made deliberately coarser than the expected three recordings: putting
two patients in one group is harmless, splitting one patient leaks.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
ROWS_PER_GROUP = 5   # average size; coarser than the ~3 recordings per patient
N_REPEATS = 3
N_FOLDS = 5


def normal_scores(X_fit, *others):
    q = QuantileTransformer(n_quantiles=min(200, len(X_fit)),
                            output_distribution="normal", random_state=0).fit(X_fit)
    return [np.clip(q.transform(a), -3, 3) for a in (X_fit, *others)]


def link_recordings(X, rows_per_group=ROWS_PER_GROUP):
    """Cluster recordings by speaker, without looking at the outcome."""
    n = len(X)
    Z, = normal_scores(X)
    P = PCA(min(150, n // 3, X.shape[1]), random_state=0).fit_transform(Z)
    E = P
    for _ in range(4):
        # Mutual nearest neighbours are almost surely the same speaker; use them
        # to estimate within-speaker variation, whiten it out, and repeat.
        D = squareform(pdist(E, "correlation"))
        np.fill_diagonal(D, np.inf)
        nn = D.argmin(1)
        i = np.flatnonzero((nn[nn] == np.arange(n)) & (np.arange(n) < nn))
        diff = P[i] - P[nn[i]]
        W = diff.T @ diff / (2 * len(i))
        W = 0.7 * W + 0.3 * np.diag(np.diag(W))
        w, V = np.linalg.eigh(W)
        E = P @ V / np.sqrt(np.maximum(w, 1e-9))
    U = E / np.linalg.norm(E, axis=1, keepdims=True)
    return fcluster(linkage(U, "ward"), max(N_FOLDS, n // rows_per_group), "maxclust")


def fit_predict(Xtr, ytr, Xte, seed):
    """Rank-averaged ensemble with fixed (untuned) settings."""
    Ztr, Zte = normal_scores(Xtr, Xte)
    lgb = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=8,
                         colsample_bytree=0.2, subsample=0.8, subsample_freq=1,
                         min_child_samples=15, n_jobs=4, random_state=seed, verbose=-1)
    et = ExtraTreesClassifier(400, min_samples_leaf=2, n_jobs=4, random_state=seed)
    svm = make_pipeline(StandardScaler(), SVC(C=1.0))
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=500))
    scores = [
        lgb.fit(Xtr, ytr).predict_proba(Xte)[:, 1],
        et.fit(Xtr, ytr).predict_proba(Xte)[:, 1],
        svm.fit(Ztr, ytr).decision_function(Zte),
        lr.fit(Ztr, ytr).predict_proba(Zte)[:, 1],
    ]
    return sum(rankdata(s) / len(s) for s in scores) / len(scores)


def cv_scores(X, y, groups, repeats=N_REPEATS):
    out = np.zeros((repeats, len(y)))
    for r in range(repeats):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=r)
        for tr, te in cv.split(X, y, groups):
            out[r, te] = fit_predict(X[tr], y[tr], X[te], r)
    return out


def cluster_ci(y, scores, groups, n_boot=1000):
    """95% interval for the mean AUC, resampling whole groups."""
    rng = np.random.default_rng(0)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(len(members), size=len(members))])
        if len(set(y[idx])) == 2:
            aucs.append(np.mean([roc_auc_score(y[idx], s[idx]) for s in scores]))
    return np.percentile(aucs, [2.5, 97.5])


def load(path):
    d = pd.read_csv(path)
    feats = [c for c in d.columns if c.startswith("feature_")]
    d = d[~d.duplicated(subset=feats)]
    X = d[feats].replace([np.inf, -np.inf], np.nan)
    return X.fillna(X.median()).fillna(0).to_numpy(float), d["outcome"].to_numpy(int)


def main(src, dst):
    X, y = load(src)
    groups = link_recordings(X)
    scores = cv_scores(X, y, groups)
    auc = float(np.mean([roc_auc_score(y, s) for s in scores]))
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    lo, hi = cluster_ci(y, scores, groups)
    print(f"AUC on unseen patients: {auc:.3f} (95% CI {lo:.3f}-{hi:.3f}); "
          f"{len(y)} recordings, {len(np.unique(groups))} groups")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
