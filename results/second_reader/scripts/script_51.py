"""Predict `outcome` from gene expression and estimate the AUC on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The data has one row per blood sample and no patient column, and a person can
contribute several samples. If samples of one person fall in both training and
test folds, a model can score well by recognising the person. So:
  1. Infer which samples come from the same person from expression alone
     (the outcome is never used for this).
  2. Cross-validate with all samples of a person in the same fold.
  3. Count each person once in the AUC.
The model is fixed in advance (strongly regularised logistic regression), so the
reported AUC is not the best of several tries.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_COMPONENTS = 10   # dominant shared components removed before matching samples
THRESHOLD = 0.25    # residual correlation above which samples are one person
REPEATS = 10


def infer_people(X):
    """Group samples by correlation of what is left after removing shared variation."""
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    sd = X.std(axis=0)
    Z = (X[:, sd > 0] - X[:, sd > 0].mean(axis=0)) / sd[sd > 0]
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(N_COMPONENTS, len(X) // 5)
    C = np.corrcoef(Z - (U[:, :k] * S[:k]) @ Vt[:k])
    D = np.clip(1 - (C + C.T) / 2, 0, 2)
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "average"),
                    1 - THRESHOLD, "distance")


def cross_validated_auc(X, y, groups, repeats=REPEATS):
    weight = 1.0 / np.bincount(groups)[groups]   # each person counts once
    people_per_class = min(len(np.unique(groups[y == c])) for c in (0, 1))
    n_splits = max(2, min(5, people_per_class))
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=0.001, max_iter=5000))
    aucs = []
    for seed in range(repeats):
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        score = np.full(len(y), np.nan)
        for train, test in cv.split(X, y, groups):
            model.fit(X[train], y[train],
                      logisticregression__sample_weight=weight[train])
            score[test] = model.decision_function(X[test])
        aucs.append(roc_auc_score(y, score, sample_weight=weight))
    return float(np.mean(aucs))


def load(path):
    data = pd.read_csv(path)
    X = data.filter(regex=r"^gene_").to_numpy(float)
    y = data["outcome"].to_numpy(int)
    return X, y


def main(input_path, output_path):
    X, y = load(input_path)
    groups = infer_people(X)
    auc = cross_validated_auc(X, y, groups)
    print(f"{len(y)} samples, about {groups.max()} people, AUC on new people {auc:.3f}")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
