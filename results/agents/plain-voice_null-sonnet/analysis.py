#!/usr/bin/env python3
"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no patient ID, but patients appear to have several recordings each. Random
cross-validation would put the same voice in train and test, so recordings are first
grouped into inferred patients (from features only, never the outcome) and whole groups
are held out. The AUC is therefore an estimate for new patients.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import DisjointSet
from scipy.spatial.distance import pdist, squareform
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

GROUP_SIZE = 3  # 756 rows with class counts 564/192, all multiples of 3
REPEATS = 5
FOLDS = 5


def infer_patients(X, size=GROUP_SIZE):
    """Merge the closest recordings first, at most `size` recordings per group."""
    n = len(X)
    Z = norm.ppf((rankdata(np.nan_to_num(X), axis=0) - 0.5) / n)
    dist = pdist(Z, "cityblock")
    square = squareform(dist)
    a, b = np.triu_indices(n, 1)
    # Only merge recordings that are among each other's closer neighbours.
    np.fill_diagonal(square, np.inf)
    limit = np.sort(square, axis=1)[:, min(9, n - 2)]
    groups = DisjointSet(range(n))
    for k in np.argsort(dist, kind="stable"):
        i, j = int(a[k]), int(b[k])
        if dist[k] > max(limit[i], limit[j]) or groups.connected(i, j):
            continue
        if groups.subset_size(i) + groups.subset_size(j) <= size:
            groups.merge(i, j)
    label = np.empty(n, dtype=int)
    for g, members in enumerate(groups.subsets()):
        label[list(members)] = g
    return label


def models(seed, n_train):
    """Two fixed models, averaged. No tuning, so no selection bias in the estimate."""
    scale = QuantileTransformer(n_quantiles=min(500, n_train), output_distribution="normal")
    return [
        make_pipeline(SimpleImputer(), scale, LogisticRegression(C=0.01, max_iter=5000)),
        make_pipeline(SimpleImputer(),
                      ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2,
                                           random_state=seed, n_jobs=-1)),
    ]


def evaluate(X, y, groups, repeats=REPEATS):
    """Mean out-of-fold AUC over repeated group-held-out cross-validation."""
    aucs = []
    for seed in range(repeats):
        pred = np.zeros(len(y))
        cv = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
        for train, test in cv.split(X, y, groups):
            for m in models(seed, len(train)):
                m.fit(X[train], y[train])
                pred[test] += m.predict_proba(X[test])[:, 1] / 2
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def load(path):
    data = pd.read_csv(path)
    X = data.filter(regex=r"^feature_").to_numpy(float)
    X[~np.isfinite(X)] = np.nan
    return X, data["outcome"].to_numpy(int)


def main(input_path, output_path):
    X, y = load(input_path)
    auc = evaluate(X, y, infer_patients(X))
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
