#!/usr/bin/env python3
"""
Predict `outcome` (inhibitor vs receptor-acting compound) from image-derived cell
features, and estimate the AUC the classifier would reach on NEW compounds.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json   ->  {"auc": <number>}

Method
------
1. Clean-up. A handful of columns contain corrupted sentinel values (|x| up to 1e18).
   Those cells are treated as missing and imputed with the column median; features
   are then z-scored inside each CV fold.

2. Honest evaluation. The file has no compound identifier, but the samples are not
   independent: the data contains tight local clusters of near-identical profiles
   (nearest-neighbour distances are ~3x smaller than a Gaussian null with the same
   covariance), i.e. replicate wells / sibling samples of the same compound. A plain
   random-split CV therefore scores a model partly on compounds it has already seen.
   We recover pseudo-compound groups by average-linkage hierarchical clustering of
   the z-scored profiles (cut to n/4 groups) and evaluate with repeated
   StratifiedGroupKFold, so every test sample's whole neighbourhood is held out.

3. Model. L2-penalised logistic regression (C=0.5) on standardised features. The
   signal is linear and spread over many weakly-informative features: regularised
   linear models clearly beat RBF-SVM, random forest and gradient boosting here.

The reported AUC is the mean out-of-fold AUC over 5 repeats of 5-fold grouped CV.
"""

import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

N_SPLITS = 5
N_REPEATS = 5
SAMPLES_PER_GROUP = 4      # cut the dendrogram to n / 4 pseudo-compounds
ABSURD = 1e3               # |value| above this is a corrupted sentinel, not a measurement


def load(path):
    df = pd.read_csv(path)
    y = df["outcome"].astype(int).to_numpy()
    feats = [c for c in df.columns if c not in ("sample_id", "outcome")]
    X = df[feats].apply(pd.to_numeric, errors="coerce")
    # corrupted / absurd values -> missing
    X = X.mask(X.abs() > ABSURD)
    med = X.median()
    X = X.fillna(med).fillna(0.0)
    # drop columns that carry no information
    X = X.loc[:, X.std(axis=0).to_numpy() > 0]
    return X.to_numpy(dtype=float), y


def pseudo_compound_groups(X, n_per_group=SAMPLES_PER_GROUP):
    """Group replicate-like samples so that CV folds never split a compound."""
    n = X.shape[0]
    k = max(2, n // n_per_group)
    if k >= n:
        return np.arange(n)
    Xs = (X - X.mean(0)) / X.std(0)
    if n <= 6000:
        Z = linkage(Xs, method="average")
        height = Z[n - k - 1, 2] + 1e-9
        return fcluster(Z, height, criterion="distance")
    from sklearn.cluster import MiniBatchKMeans  # fallback for very large files
    return MiniBatchKMeans(n_clusters=k, random_state=0, n_init=3).fit_predict(Xs)


def grouped_cv_auc(X, y, groups, model):
    aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        oof = np.full(len(y), np.nan)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            m = clone(model).fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        ok = ~np.isnan(oof)
        if ok.sum() > 1 and len(np.unique(y[ok])) == 2:
            aucs.append(roc_auc_score(y[ok], oof[ok]))
    return float(np.mean(aucs)) if aucs else float("nan")


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    X, y = load(in_path)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000))
    groups = pseudo_compound_groups(X)
    auc = grouped_cv_auc(X, y, groups, model)

    with open(out_path, "w") as fh:
        json.dump({"auc": round(float(auc), 4)}, fh)
    print(f"n={len(y)} features={X.shape[1]} groups={len(np.unique(groups))} auc={auc:.4f}")


if __name__ == "__main__":
    main()
