#!/usr/bin/env python3
"""Estimate the AUC for predicting `outcome` from blood features in NEW people.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

* People can contribute several samples, so all of a person's samples stay in the
  same fold (otherwise the model can recognise the person and the AUC is inflated).
* The model is fixed in advance: the mean of three classifiers. The best-scoring
  one is deliberately not picked, because that would bias the AUC upwards.
* Every data-dependent step (scaling, feature selection) is fitted on training folds.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load(path):
    d = pd.read_csv(path)
    X = d.filter(regex=r"^feature_").fillna(0).to_numpy(float)
    return X, d["outcome"].to_numpy(int), d["person_id"].astype(str).to_numpy()


def preprocess(X):
    """Per-sample only: centre detected (log2) levels on the sample median to
    remove dilution differences; non-detects get a fixed low value."""
    detected = X != 0
    M = np.where(detected, X, np.nan)
    M[~detected.any(axis=1)] = 0  # avoids an all-NaN row
    return np.where(detected, X - np.nanmedian(M, axis=1)[:, None], -5.0)


def models(n_features):
    return [
        make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=5000)),
        make_pipeline(SelectKBest(f_classif, k=min(50, n_features)), StandardScaler(),
                      LogisticRegression(C=0.01, max_iter=5000)),
        RandomForestClassifier(n_estimators=150, max_features="sqrt", random_state=0,
                               n_jobs=4),
    ]


def cv_auc(A, y, groups, repeats):
    # Each person counts once, however many samples they gave.
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv]
    aucs = []
    for seed in range(repeats):
        pred = np.zeros(len(y))
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for train, test in cv.split(A, y, groups):
            for m in models(A.shape[1]):
                m.fit(A[train], y[train])
                pred[test] += m.predict_proba(A[test])[:, 1] / 3
        aucs.append(roc_auc_score(y, pred, sample_weight=w))
    return float(np.mean(aucs))


def main(inp, out):
    X, y, groups = load(inp)
    auc = cv_auc(preprocess(X), y, groups, repeats=30)
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"AUC (new people): {auc:.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
