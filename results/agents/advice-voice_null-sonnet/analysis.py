"""Predict `outcome` from voice features; estimate AUC on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no patient ID, but recordings of one person look much alike. Likely
same-person recordings are grouped from the features alone (never the outcome)
and kept on the same side of every cross-validation split.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

MIN_CORRELATION = 0.25   # rows less alike than this are never grouped
DEFAULT_PER_PERSON = 3   # used when the data show no clear repeat count
N_SPLITS, N_REPEATS = 10, 3


def capped_clusters(C, cap):
    """Average-linkage clustering on similarity C, at most `cap` rows per group."""
    n = len(C)
    A = C.copy()                      # average similarity between clusters
    S = C.copy()                      # same, with forbidden merges set to -inf
    size, labels = np.ones(n), np.arange(n)
    while True:
        i, j = divmod(int(S.argmax()), n)
        if not S[i, j] > MIN_CORRELATION:
            break
        A[i] = (size[i] * A[i] + size[j] * A[j]) / (size[i] + size[j])
        A[:, i] = A[i]
        size[i] += size[j]
        size[j] = np.inf
        labels[labels == j] = i
        S[j], S[:, j] = -np.inf, -np.inf
        S[i] = np.where(size + size[i] <= cap, A[i], -np.inf)
        S[i, i] = -np.inf
        S[:, i] = S[i]
    return np.unique(labels, return_inverse=True)[1]


def repeats_per_person(C):
    """A sharp fall from the k-th to the (k+1)-th neighbour means k+1 rows each."""
    S = -np.sort(-C, axis=1)          # the diagonal is -inf, so it sorts last
    typical = np.median(S[:, :min(10, len(C) - 1)], axis=0)
    drops = typical[:-1] - typical[1:]
    k = int(drops.argmax())
    return k + 2 if drops[k] > 0.1 else DEFAULT_PER_PERSON


def infer_groups(X):
    """Label rows that probably come from the same individual (outcome unused).

    Plain correlation finds a first set of likely pairs. Those pairs show which
    features stay stable within a person and how the others co-vary between
    repeats; the similarity is re-weighted accordingly and the rows regrouped.
    """
    n = len(X)
    Z = norm.ppf((rankdata(X, axis=0) - 0.5) / n)   # robust to scale and outliers
    Z = Z[:, Z.std(axis=0) > 1e-12]
    Z = (Z - Z.mean(axis=0)) / Z.std(axis=0)
    C = np.corrcoef(Z)
    np.fill_diagonal(C, -np.inf)
    nearest = C.argmax(axis=1)
    pairs = np.array([(i, j) for i, j in enumerate(nearest)
                      if nearest[j] == i and i < j])
    labels = capped_clusters(C, DEFAULT_PER_PERSON)

    for _ in range(3):
        if len(pairs) < 10:
            break
        diff = (Z[pairs[:, 0]] - Z[pairs[:, 1]]) / np.sqrt(2)
        reliability = np.clip(1 - (diff ** 2).mean(axis=0), 0, None)
        weight = reliability ** 2
        # shrunk whitening of the within-person variation
        _, sv, Vt = np.linalg.svd(diff * weight, full_matrices=False)
        var = sv ** 2 / len(pairs)
        ridge = 3 * var.mean()
        if not ridge > 0:
            break
        A = Z * weight
        A = A + ((A @ Vt.T) * (np.sqrt(ridge / (var + ridge)) - 1)) @ Vt
        C = np.corrcoef(A)
        np.fill_diagonal(C, -np.inf)
        labels = capped_clusters(C, repeats_per_person(C))
        pairs = np.array([(i, j) for i in range(n)
                          for j in np.flatnonzero(labels == labels[i]) if j > i])
    return labels


def models(seed):
    # Fixed in advance: no tuning against the cross-validation score.
    return [
        make_pipeline(StandardScaler(),
                      LogisticRegression(C=0.01, max_iter=5000)),
        ExtraTreesClassifier(n_estimators=300, max_features="sqrt",
                             min_samples_leaf=2, random_state=seed, n_jobs=-1),
        LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=15,
                       min_child_samples=20, colsample_bytree=0.2,
                       subsample=0.8, subsample_freq=1, reg_lambda=1.0,
                       random_state=seed, n_jobs=4, verbose=-1),
    ]


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    y = data["outcome"].to_numpy()
    features = data.drop(columns=["outcome", "sample_id"], errors="ignore")
    features = features.apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median()).fillna(0.0)
    X = features.to_numpy(float)
    groups = infer_groups(X)

    # Heavy-tailed measurements: a row-independent log transform for all models.
    X = np.sign(X) * np.log1p(np.abs(X))

    aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for train, test in cv.split(X, y, groups):
            fitted = [m.fit(X[train], y[train]) for m in models(seed)]
            oof[test] = np.mean([m.predict_proba(X[test])[:, 1] for m in fitted], axis=0)
        aucs.append(roc_auc_score(y, oof))

    auc = float(np.mean(aucs))
    print(f"rows={len(y)} inferred_groups={len(np.unique(groups))} "
          f"AUC={auc:.4f} per_repeat={np.round(aucs, 4).tolist()}")
    with open(output_path, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
