"""Estimate the new-patient AUC of an ECG classifier.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has one row per recording and no patient identifier, but many patients were
recorded more than once. Plain cross-validation then puts the same patient in training
and test and mostly measures patient recognition. We therefore
  1. infer which recordings belong to the same patient from the features alone
     (outcome is never used for this), and
  2. cross-validate with every inferred patient kept entirely within one fold.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

warnings.filterwarnings("ignore")

SIMILARITY = 0.45  # AUC is flat for thresholds 0.30-0.50; it inflates above that
REPEATS = 8
FOLDS = 5


def load(path):
    d = pd.read_csv(path)
    d = d[d["outcome"].notna()].reset_index(drop=True)
    X = d[[c for c in d.columns if c.startswith("feature_")]].astype(float)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, X.nunique() > 1]
    X = X.loc[:, ~X.T.duplicated().values]  # many columns are exact copies
    return X, d["outcome"].astype(int).values


def cosine(W):
    W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
    return W @ W.T


def infer_patients(X, similarity=SIMILARITY):
    """Cluster recordings into patients. Uses features only."""
    n = len(X)
    Q = X.fillna(X.median()).values
    Q = QuantileTransformer(n_quantiles=min(100, n), output_distribution="normal").fit_transform(Q)
    Q = StandardScaler().fit_transform(np.clip(Q, -3, 3))
    k = min(100, int(0.3 * n), Q.shape[1])
    # Whitening removes the variation shared by everyone (e.g. heart rate).
    Z = np.linalg.svd(Q, full_matrices=False)[0][:, :k] * np.sqrt(n)
    i, j = np.triu_indices(n, 1)
    S = cosine(Z)
    # Reweight components by how well they repeat within the closest pairs.
    for it in range(4):
        top = np.argsort(-S[i, j])[: max(10, int((0.18 if it == 0 else 0.3) * n))]
        a, b = Z[i[top]], Z[j[top]]
        r = np.clip((a * b).sum(0) / (0.5 * (a**2 + b**2).sum(0)), 0, 0.97)
        r = 0.9 * r + 0.1 * r.mean()
        S = cosine(Z * np.sqrt(r / (1 - r**2)))
    D = np.clip(1 - S, 0, 2)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "average"), 1 - similarity, "distance")


def models(seed):
    return [
        make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(200, min_samples_leaf=3, max_features=0.2, n_jobs=4, random_state=seed),
        ),
        make_pipeline(
            SimpleImputer(strategy="median"),
            QuantileTransformer(n_quantiles=50, output_distribution="normal"),
            StandardScaler(),
            LogisticRegression(C=0.001, max_iter=2000),
        ),
    ]


def grouped_auc(X, y, groups, repeats=REPEATS):
    """Mean AUC over repeats, and out-of-fold scores averaged over repeats."""
    A, aucs, total = X.values, [], np.zeros(len(y))
    for seed in range(repeats):
        score = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(A, y, groups):
            for m in models(seed):
                p = m.fit(A[tr], y[tr]).predict_proba(A[te])[:, 1]
                score[te] += rankdata(p) / len(te)
        aucs.append(roc_auc_score(y, score))
        total += score
    return float(np.mean(aucs)), total / repeats


def main(inp, out):
    X, y = load(inp)
    groups = infer_patients(X)
    auc, _ = grouped_auc(X, y, groups)
    print(f"{len(y)} recordings, {len(np.unique(groups))} inferred patients, AUC {auc:.3f}")
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
