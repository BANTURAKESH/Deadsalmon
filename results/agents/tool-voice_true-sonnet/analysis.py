"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predicts `outcome` from the feature columns and estimates the AUC on NEW PATIENTS.

The file has no patient column, but it holds repeat recordings of the same people.
Recordings that look alike are therefore grouped (without using the outcome), and a
group is never split between training and test data. Nothing is selected or tuned on
the outcome: the model settings are fixed, and all preprocessing is fit on training folds.
"""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from lightgbm import LGBMClassifier
from scipy.sparse.csgraph import connected_components
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MAX_GROUP = 3      # this cohort appears to have 3 recordings per person
MIN_SIMILARITY = 0.3
N_SPLITS, N_REPEATS = 5, 4


def group_recordings(X, max_group=MAX_GROUP):
    """Greedy average-linkage clustering of rows with a size cap. Never sees the outcome."""
    X = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(X)
    n = len(X)
    Z = norm.ppf((rankdata(X, axis=0) - 0.5) / n)
    Z = Z[:, Z.std(0) > 0]
    Z = (Z - Z.mean(0)) / Z.std(0)
    Z -= Z.mean(1, keepdims=True)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    S = Z @ Z.T
    # A two-valued measurement (such as sex) should not differ within one person.
    for j in range(X.shape[1]):
        if len(np.unique(X[:, j])) == 2:
            S[X[:, j][:, None] != X[:, j][None, :]] = -np.inf
    np.fill_diagonal(S, -np.inf)

    group, size, alive = np.arange(n), np.ones(n), np.ones(n, bool)
    while True:
        i, j = divmod(int(np.argmax(S)), n)
        if not S[i, j] >= MIN_SIMILARITY:
            break
        merged = (size[i] * S[i] + size[j] * S[j]) / (size[i] + size[j])
        S[i], S[:, i] = merged, merged
        size[i] += size[j]
        alive[j] = False
        group[group == j] = i
        S[j], S[:, j] = -np.inf, -np.inf
        S[i, i] = -np.inf
        full = ~alive | (size + size[i] > max_group)
        S[i, full], S[full, i] = -np.inf, -np.inf
    return group


def patient_groups(X):
    """Join rows that EITHER method links, so that fewer repeats straddle train and test.

    Over-grouping costs little here, whereas a missed repeat inflates the AUC.
    """
    a = group_recordings(X)
    b = find_groups(X).groups
    linked = (a[:, None] == a[None, :]) | (b[:, None] == b[None, :])
    return connected_components(linked, directed=False)[1]


def models(seed):
    def prep():
        return SimpleImputer(strategy="median", keep_empty_features=True)

    return [
        make_pipeline(prep(), StandardScaler(),
                      LogisticRegression(C=0.01, max_iter=5000)),
        make_pipeline(prep(), ExtraTreesClassifier(
            n_estimators=200, min_samples_leaf=2, max_features="sqrt",
            random_state=seed, n_jobs=1)),
        make_pipeline(prep(), LGBMClassifier(
            n_estimators=150, learning_rate=0.03, num_leaves=15, min_child_samples=15,
            colsample_bytree=0.3, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
            random_state=seed, n_jobs=1, verbose=-1)),
    ]


def cross_validated_auc(X, y, groups, n_repeats=N_REPEATS):
    """Mean over repeats of the pooled out-of-fold AUC of the averaged probabilities."""
    aucs = []
    for seed in range(n_repeats):
        pred = np.full(len(y), np.nan)
        cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
        for train, test in cv.split(X, y, groups):
            pred[test] = np.mean(
                [m.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
                 for m in models(seed)], axis=0)
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def load(path):
    data = pd.read_csv(path)
    y = data["outcome"].to_numpy()
    X = data.drop(columns=["outcome", "sample_id"], errors="ignore").to_numpy(float)
    X[~np.isfinite(X)] = np.nan
    return X, y


def main(input_path, output_path):
    X, y = load(input_path)
    auc = cross_validated_auc(X, y, patient_groups(X))
    with open(output_path, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
