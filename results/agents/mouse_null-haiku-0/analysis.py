"""Estimate how well the protein profile predicts the genetic condition (outcome) in new mice.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has one row per measurement, and several measurements come from the same mouse.
There is no mouse ID column, so mice are approximated by clustering rows on their protein
profiles (average linkage, correlation distance, cut at CLUSTER_DISTANCE). Ordinary K-fold
CV leaks because replicates of one mouse land in both train and test folds (it gave ~0.999
AUC). Grouped CV keeps each cluster in a single fold, so the score estimates performance on
mice the model has not seen. The reported AUC is the pooled out-of-fold AUC.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

CLUSTER_DISTANCE = 0.25  # correlation distance cut; coarser = more conservative grouping
N_SPLITS = 5


def load(path):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    X = df[feats].astype(float).values
    y = df["outcome"].astype(int).values
    return X, y


def make_groups(X):
    """Approximate mouse identity by clustering rows on their (log, standardized) profiles."""
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.log(np.clip(X, 1e-9, None))
    med = np.nanmedian(L, axis=0)
    L = np.where(np.isnan(L), med, L)
    sd = L.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (L - L.mean(axis=0)) / sd
    D = 1.0 - np.corrcoef(Z)
    D = np.clip((D + D.T) / 2.0, 0.0, None)
    np.fill_diagonal(D, 0.0)
    Lk = linkage(squareform(D, checks=False), method="average")
    return fcluster(Lk, CLUSTER_DISTANCE, criterion="distance")


def grouped_oof_auc(X, y, groups):
    n_groups = len(np.unique(groups))
    n_splits = min(N_SPLITS, n_groups)
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
        model.fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y = load(sys.argv[1])
    groups = make_groups(X)
    auc = grouped_oof_auc(X, y, groups)
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(float(auc), 4)}, fh)


if __name__ == "__main__":
    main()
