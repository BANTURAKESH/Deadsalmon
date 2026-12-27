#!/usr/bin/env python3
"""
Predict `outcome` (inhibitor vs receptor-acting compound) from cell-image features
and estimate the AUC the classifier would reach on *new* compounds.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json   ->  {"auc": <number>}

Why it is not a plain cross-validation
--------------------------------------
The rows are not independent: the file contains several replicate images per
biological unit ("individual"), and no column says which rows belong together.
Held-out-feature checks show that a clustering of the samples into ~n/4.5 groups
explains far more variance in feature columns that were never used to build it
than chance allows, i.e. the groups are real latent entities rather than noise.
If replicates of one individual land in both train and test, a model can
recognise the individual instead of the compound and the AUC is inflated
(0.80 here instead of 0.66).

So the script
  1. rank-normalises the features (a few columns carry absurd 1e18 outliers),
  2. recovers the latent groups by unsupervised Ward clustering in whitened
     PCA space (labels are never used),
  3. scores with repeated StratifiedGroupKFold so that an individual is
     always entirely in train or entirely in test.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

N_SPLITS = 5
N_REPEATS = 5
ROWS_PER_GROUP = 4.5   # average group size estimated from held-out-feature validation
N_PC = 50


def load(path):
    df = pd.read_csv(path)
    feat = [c for c in df.columns if c.startswith("feature_")]
    X = df[feat].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    # a handful of columns contain corrupted huge values; the rank transform
    # below makes them harmless, NaNs get the middle rank.
    X = np.where(np.isfinite(X), X, np.nan)
    y = df["outcome"].to_numpy().astype(int)
    return X, y


def rank_normalise(X):
    Z = np.empty_like(X, dtype=float)
    for j in range(X.shape[1]):
        col = X[:, j]
        ok = np.isfinite(col)
        r = np.full(len(col), (ok.sum() + 1) / 2.0)
        if ok.any():
            r[ok] = rankdata(col[ok])
        Z[:, j] = r
    Z -= Z.mean(0)
    sd = Z.std(0)
    sd[sd == 0] = 1.0
    return Z / sd


def find_groups(Z):
    """Recover the latent per-individual groups without using the labels."""
    n = Z.shape[0]
    k = int(round(n / ROWS_PER_GROUP))
    k = max(2, min(k, n - 1))
    npc = max(2, min(N_PC, n - 1, Z.shape[1]))
    P = PCA(n_components=npc, whiten=True, random_state=0).fit_transform(Z)
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(P)


def make_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.03, penalty="l2", max_iter=5000),
    )


def grouped_auc(Z, y, groups):
    aucs = []
    for rep in range(N_REPEATS):
        oof = np.full(len(y), np.nan)
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=rep)
        for tr, te in cv.split(Z, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            m = make_model()
            m.fit(Z[tr], y[tr])
            oof[te] = m.predict_proba(Z[te])[:, 1]
        ok = np.isfinite(oof)
        if len(np.unique(y[ok])) == 2:
            aucs.append(roc_auc_score(y[ok], oof[ok]))
    return float(np.mean(aucs)) if aucs else float("nan")


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y = load(sys.argv[1])
    Z = rank_normalise(X)
    groups = find_groups(Z)
    auc = grouped_auc(Z, y, groups)
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print(f"grouped AUC = {auc:.4f}  ({len(np.unique(groups))} groups, {len(y)} rows)")


if __name__ == "__main__":
    main()
