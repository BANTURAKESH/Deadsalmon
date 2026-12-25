"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC, on NEW PATIENTS, of a classifier predicting `outcome` from gene_* columns.

The file has one row per blood sample and no patient column, but samples from the same
patient have correlated expression profiles. Patients are recovered by clustering samples
(labels are not used), and cross-validation keeps each patient entirely in train or test.
All scaling and gene selection is fitted inside the training folds. The classifier was
fixed in advance: the sum of the standardised scores of an L2 logistic regression on all
genes and one on the 50 genes with the largest training-fold F statistic.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def infer_patients(X):
    """Group samples whose profile correlation stands clear of the unrelated-pair bulk."""
    n = len(X)
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    C = np.corrcoef(Z)
    c = np.sort(C[np.triu_indices(n, 1)])
    med = np.median(c)
    sd = 1.4826 * np.median(np.abs(c - med))
    floor = med + 6 * sd
    if c[-1] <= floor:
        return np.arange(n)  # no related samples: every row is its own patient
    # Cut in the widest gap between the unrelated bulk and the related pairs.
    s = c[max(np.searchsorted(c, floor) - 1, 0):]
    i = np.argmax(np.diff(s))
    cut = (s[i] + s[i + 1]) / 2
    D = np.clip(1 - C, 0, None)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "average"), 1 - cut, "distance")


def fit_score(Xtr, ytr, Xte):
    models = [
        make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=2000)),
        make_pipeline(StandardScaler(), SelectKBest(f_classif, k=min(50, Xtr.shape[1])),
                      LogisticRegression(C=1e-2, max_iter=2000)),
    ]
    total = np.zeros(len(Xte))
    for m in models:
        m.fit(Xtr, ytr)
        total += m.decision_function(Xte) / (m.decision_function(Xtr).std() + 1e-12)
    return total


def cv_auc(X, y, groups, repeats=10, seed=0):
    """Mean within-fold AUC over repeated stratified patient-level 5-fold CV."""
    per_class = min(len(np.unique(groups[y == k])) for k in (0, 1))
    k = max(2, min(5, per_class))
    aucs = []
    for r in range(repeats):
        cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed + r)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) == 2 and len(np.unique(y[tr])) == 2:
                aucs.append(roc_auc_score(y[te], fit_score(X[tr], y[tr], X[te])))
    return float(np.mean(aucs))


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("gene_")]]
    return X.fillna(X.median()).fillna(0).to_numpy(float), d["outcome"].to_numpy(int)


if __name__ == "__main__":
    X, y = load(sys.argv[1])
    groups = infer_patients(X)
    auc = cv_auc(X, y, groups)
    print(f"{len(y)} samples, {len(np.unique(groups))} inferred patients, AUC {auc:.3f}")
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": auc}, f)
