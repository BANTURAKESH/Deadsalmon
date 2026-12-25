"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC of a voice classifier on NEW patients.

The data has no patient ID, but holds repeat recordings of the same person. If
those land in both training and test folds, the model recognises the person and
the AUC is inflated. So patients are first inferred from the acoustic features
alone (the outcome is never used), and cross-validation keeps each inferred
patient in a single fold.

Assumption: at most MAX_PER_PATIENT recordings per patient.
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
from sklearn.svm import SVC

MAX_PER_PATIENT = 3
REFINEMENTS = 4
FOLDS = 5
REPEATS = 5


def normal_scores(X):
    """Rank-based normal scores per column; missing values become 0."""
    Z = np.zeros(X.shape)
    for j in range(X.shape[1]):
        ok = np.isfinite(X[:, j])
        if ok.sum() > 1:
            Z[ok, j] = norm.ppf((rankdata(X[ok, j]) - 0.5) / ok.sum())
    return Z / np.where(Z.std(0) > 0, Z.std(0), 1)


def group_rows(Z):
    """Merge the most correlated rows first (average linkage, capped size)."""
    n = len(Z)
    C = np.nan_to_num(np.corrcoef(Z))
    owner = np.arange(n)
    members = {i: [i] for i in range(n)}
    rows, cols = np.triu_indices(n, 1)
    for k in np.argsort(-C[rows, cols], kind="stable"):
        a, b = owner[rows[k]], owner[cols[k]]
        if (a != b and len(members[a]) + len(members[b]) <= MAX_PER_PATIENT
                and C[np.ix_(members[a], members[b])].mean() > 0.3):
            owner[members[b]] = a
            members[a] += members.pop(b)
    return owner


def infer_patients(Z):
    """Group rows, then re-weight features by how stable they are within a group and regroup."""
    groups = group_rows(Z)
    for _ in range(REFINEMENTS):
        multi = [np.flatnonzero(groups == g) for g in np.unique(groups)]
        multi = [i for i in multi if len(i) > 1]
        if not multi:
            break
        within = sum(((Z[i] - Z[i].mean(0)) ** 2).sum(0) for i in multi) / sum(len(i) - 1 for i in multi)
        stability = np.clip(1 - within, 0, 0.98)
        if not stability.any():
            break
        W = Z * np.sqrt(stability / (1 - stability))
        groups = group_rows(W - W.mean(1, keepdims=True))
    return groups


def predict(Z_train, y_train, Z_test):
    """Fixed, untuned ensemble: average of the within-test-fold ranks of three models."""
    scores = [
        ExtraTreesClassifier(300, min_samples_leaf=2, n_jobs=-1, random_state=0)
        .fit(Z_train, y_train).predict_proba(Z_test)[:, 1],
        LogisticRegression(C=0.01, max_iter=5000).fit(Z_train, y_train).predict_proba(Z_test)[:, 1],
        SVC(C=1).fit(Z_train, y_train).decision_function(Z_test),
    ]
    return np.mean([rankdata(s) / len(s) for s in scores], axis=0)


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    data = data[data["outcome"].notna()]
    y = data["outcome"].to_numpy().astype(int)
    X = data.filter(like="feature_").apply(pd.to_numeric, errors="coerce").to_numpy(float)
    Z = normal_scores(X)  # uses no labels
    groups = infer_patients(Z)

    aucs = []
    for seed in range(REPEATS):
        splitter = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
        fold_aucs, weights = [], []
        for train, test in splitter.split(Z, y, groups):
            pos = y[test].sum()
            if len(np.unique(y[train])) < 2 or pos in (0, len(test)):
                continue
            fold_aucs.append(roc_auc_score(y[test], predict(Z[train], y[train], Z[test])))
            weights.append(pos * (len(test) - pos))
        aucs.append(np.average(fold_aucs, weights=weights))
    auc = float(np.mean(aucs))

    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"{len(y)} recordings, {len(np.unique(groups))} inferred patients, AUC {auc:.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
