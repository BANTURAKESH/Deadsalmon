"""Estimate the AUC for predicting `outcome` from ECG features in NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no patient ID, but patients appear to contribute several recordings.
Random cross-validation then puts the same patient in training and test, and the
model scores well by recognising the patient. We therefore infer groups of
look-alike recordings from the features alone (never the outcome) and keep each
group within one fold. Groups are deliberately coarse (about 4 recordings each):
splitting a patient inflates the AUC, whereas merging patients costs little.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import norm, rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

RECORDINGS_PER_GROUP = 4
N_REPEATS = 8
N_FOLDS = 5


def cosine(T):
    T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    return T @ T.T


def infer_groups(X):
    """Cluster recordings that look like the same patient. Label-free."""
    n = len(X)
    Z = X.fillna(X.median())
    Z = Z.loc[:, Z.std() > 0].T.drop_duplicates().T.to_numpy(float)
    Z = np.apply_along_axis(lambda v: norm.ppf((rankdata(v) - 0.5) / n), 0, Z)
    Z = (Z - Z.mean(0)) / Z.std(0)
    k = min(60, Z.shape[1], n // 3)
    T = PCA(k, whiten=True, random_state=0).fit_transform(Z)
    S = cosine(T[:, :40])
    # Learn which directions are stable within a patient, using mutual nearest
    # neighbours as provisional repeat pairs.
    for _ in range(4):
        C = S.copy()
        np.fill_diagonal(C, -9)
        j = C.argmax(1)
        pairs = sorted((a for a in range(n) if j[j[a]] == a and a < j[a]),
                       key=lambda a: -C[a, j[a]])
        pairs = pairs[:max(20, int(0.7 * len(pairs)))]
        D = (T[pairs] - T[j[pairs]]) / np.sqrt(2)
        W = D.T @ D / len(D)
        W = 0.7 * W + 0.3 * np.trace(W) / k * np.eye(k)
        w, V = np.linalg.eigh(W)
        S = cosine(T @ V * np.sqrt(np.clip(1 - w, 0.02, 1) / w))
    D = np.clip(1 - (S + S.T) / 2, 0, None)
    np.fill_diagonal(D, 0)
    tree = linkage(squareform(D, checks=False), "average")
    return fcluster(tree, max(2 * N_FOLDS, n // RECORDINGS_PER_GROUP), "maxclust")


def fit_predict(Xtr, ytr, Xte, seed):
    prep = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        QuantileTransformer(n_quantiles=min(100, len(Xtr)),
                            output_distribution="normal", random_state=0))
    A, B = np.clip(prep.fit_transform(Xtr), -3, 3), np.clip(prep.transform(Xte), -3, 3)
    trees = ExtraTreesClassifier(250, min_samples_leaf=3, max_features=0.1,
                                 n_jobs=4, random_state=seed)
    linear = LogisticRegression(C=0.001, max_iter=1000)
    return np.mean([m.fit(A, ytr).predict_proba(B)[:, 1] for m in (trees, linear)], axis=0)


def main(src, dst):
    df = pd.read_csv(src)
    y = df["outcome"].to_numpy(int)
    X = df[[c for c in df.columns if c.startswith("feature_")]].astype(float)
    X = X.replace([np.inf, -np.inf], np.nan)
    groups = infer_groups(X)
    Xv = X.to_numpy()

    preds, aucs = [], []
    for seed in range(N_REPEATS):
        p = np.zeros(len(y))
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(Xv, y, groups):
            p[te] = fit_predict(Xv[tr], y[tr], Xv[te], seed)
        preds.append(p)
        aucs.append(roc_auc_score(y, p))
    auc = float(np.mean(aucs))

    # Interval: resample whole groups, not recordings.
    rng = np.random.default_rng(0)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    boot = []
    for _ in range(500):
        i = np.concatenate([members[g] for g in rng.integers(len(members), size=len(members))])
        if 0 < y[i].sum() < len(i):
            boot.append(np.mean([roc_auc_score(y[i], p[i]) for p in preds]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{len(y)} recordings, {len(members)} groups; grouped AUC {auc:.3f} "
          f"(95% CI {lo:.3f}-{hi:.3f}); repeats {np.round(aucs, 3)}")
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
