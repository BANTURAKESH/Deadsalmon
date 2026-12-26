"""Predict the pregnancy-complication outcome from single-cell gene expression.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Cells from the same patient share outcome and expression profile, so plain
random cross-validation over cells overstates performance on new patients.
The file has no patient identifier, so patients are approximated by clustering
cells on their expression profile, and folds hold out whole clusters
(GroupKFold). This is conservative: it also removes real cell-state signal.
The AUC is the mean per-fold AUC, averaged over several cluster granularities.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb

warnings.filterwarnings("ignore")

SEED = 0
CLUSTER_COUNTS = (10, 20, 40)
N_FOLDS = 5


def make_model():
    return lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=8,
        min_child_samples=10,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.3,
        n_jobs=1,
        verbose=-1,
        random_state=SEED,
    )


def cell_groups(X, k):
    """Approximate patients by clustering cells on their expression profile."""
    Xs = StandardScaler().fit_transform(X)
    Z = PCA(min(30, Xs.shape[0] - 1, Xs.shape[1]), random_state=SEED).fit_transform(Xs)
    return AgglomerativeClustering(n_clusters=k, linkage="average", metric="cosine").fit_predict(Z)


def grouped_auc(X, y, groups):
    n_folds = min(N_FOLDS, len(np.unique(groups)))
    aucs = []
    for tr, te in GroupKFold(n_folds).split(X, y, groups):
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        model = make_model()
        model.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], model.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs)) if aucs else float("nan")


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    y = df["outcome"].to_numpy().astype(int)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    X = df[gene_cols].to_numpy(dtype=float)
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("outcome must be binary 0/1")

    results = []
    for k in CLUSTER_COUNTS:
        k = min(k, len(y) // 5)
        if k < N_FOLDS:
            continue
        groups = cell_groups(X, k)
        results.append(grouped_auc(X, y, groups))

    auc = float(np.nanmean(results)) if results else float("nan")
    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
