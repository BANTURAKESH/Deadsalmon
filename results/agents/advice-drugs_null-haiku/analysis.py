"""Estimate how well cell-image features predict compound outcome (inhibitor=1 vs receptor=0).

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
------
1. Features are all columns named feature_*. Missing values are median-filled.
2. Rows that look like the same individual are grouped before splitting. No column
   identifies individuals, so groups are inferred from similarity: each feature is
   rank-transformed, the top 5 principal components (shared/batch-like variation)
   are removed, and rows are clustered by correlation (average linkage) into
   about n/9 groups. Rows in one group are never split between train and test.
3. A quantile-normalised, regularised logistic regression is scored with
   GroupKFold; the AUC is computed on pooled out-of-fold predictions, averaged over
   a few random assignments of groups to folds.
Random (ungrouped) splits are not used because near-duplicate rows inflate their AUC.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")


def load(path):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    if not feats:
        feats = [c for c in df.columns if c not in ("sample_id", "outcome")]
    X = df[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median()).fillna(0.0).values.astype(float)
    y = df["outcome"].astype(int).values
    return X, y


def infer_groups(X, n_pcs=5):
    """Cluster rows that look like the same individual (label-free)."""
    n = X.shape[0]
    R = pd.DataFrame(X).rank(axis=0).values
    R = (R - R.mean(0)) / (R.std(0) + 1e-9)
    u, s, vt = np.linalg.svd(R - R.mean(0), full_matrices=False)
    k = min(n_pcs, len(s))
    Rk = R - (u[:, :k] * s[:k]) @ vt[:k]
    D = 1.0 - np.corrcoef(Rk)
    D = np.nan_to_num(D, nan=1.0)
    np.fill_diagonal(D, 0.0)
    D = np.clip((D + D.T) / 2, 0, None)
    L = linkage(squareform(D, checks=False), method="average")
    n_groups = max(5, int(round(n / 9)))
    return fcluster(L, min(n_groups, n), criterion="maxclust") - 1


def make_model():
    return make_pipeline(
        QuantileTransformer(n_quantiles=200, output_distribution="normal"),
        LogisticRegression(C=0.05, max_iter=2000),
    )


def grouped_auc(X, y, groups, seeds=(0, 1, 2)):
    n_groups = groups.max() + 1
    n_splits = min(5, n_groups)
    aucs = []
    for seed in seeds:
        perm = np.random.RandomState(seed).permutation(n_groups)
        g = perm[groups]
        pred = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=n_splits).split(X, y, g):
            model = make_model().fit(X[tr], y[tr])
            pred[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y = load(sys.argv[1])
    groups = infer_groups(X)
    auc = grouped_auc(X, y, groups)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
