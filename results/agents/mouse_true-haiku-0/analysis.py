#!/usr/bin/env python3
"""Does the brain protein profile predict the genetic condition (outcome)?

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Writes {"auc": <float>} to OUTPUT.json, where the AUC is the out-of-fold
estimate on mice the model has never seen.

Why grouped CV: the protein profiles come in tight clusters (a row's nearest
neighbour is typically far closer than a random pair, and neighbours always
share the outcome). These look like repeated measurements of the same mouse.
Ordinary random CV would put a mouse's repeats in both train and test folds
and inflate the AUC (a random forest reaches ~0.99+). We therefore group rows
that are close in protein space and hold out whole groups together.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Rows whose standardized log-protein profiles lie within this Euclidean
# distance are treated as the same mouse. At 3.5 every group is pure in
# outcome, while larger radii start merging different outcomes.
GROUP_RADIUS = 3.5
N_FOLDS = 5
N_REPEATS = 3
SEED = 0


def make_groups(X):
    """Connected components of rows closer than GROUP_RADIUS (unsupervised)."""
    L = np.log(np.clip(X, 1e-6, None))
    L = SimpleImputer(strategy="median").fit_transform(L)
    Z = StandardScaler().fit_transform(L)
    pairs = cKDTree(Z).query_pairs(r=GROUP_RADIUS, output_type="ndarray")
    n = len(Z)
    if len(pairs) == 0:
        return np.arange(n)
    adj = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)
    )
    _, labels = connected_components(adj, directed=False)
    return labels


def make_models(seed):
    """Ensemble members; missing values are handled inside each model."""
    return [
        make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            SVC(C=1.0, probability=True, random_state=seed),
        ),
        HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, random_state=seed
        ),
        make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=500, min_samples_leaf=2, random_state=seed, n_jobs=-1
            ),
        ),
    ]


def grouped_oof_auc(X, y, groups, seed):
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        probs = []
        for model in make_models(seed):
            model.fit(X[tr], y[tr])
            probs.append(model.predict_proba(X[te])[:, 1])
        oof[te] = np.mean(probs, axis=0)
    return roc_auc_score(y, oof)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    df = pd.read_csv(in_path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    X = df[feats].astype(float).to_numpy()
    y = df["outcome"].astype(int).to_numpy()

    groups = make_groups(X)
    aucs = [grouped_oof_auc(X, y, groups, SEED + r) for r in range(N_REPEATS)]
    auc = float(np.mean(aucs))

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
