"""Estimate the AUC of a voice-feature classifier on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Each patient has several recordings, so recordings are not independent. Recordings are averaged to
one row per patient before cross-validation, so no patient is ever in both training and test folds.
All preprocessing is fitted inside the training fold. One fixed model is used: there is no
model or feature selection, so the cross-validated AUC is not inflated by picking a winner.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler

FOLDS = 5
REPEATS = 10


def clip(X):
    return np.clip(X, -3, 3)


def load_patients(path):
    """One row per patient: mean of each feature over that patient's recordings."""
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan)
    groups = df.groupby("patient_id", sort=True)
    if (groups["outcome"].nunique() != 1).any():
        raise ValueError("outcome is missing or differs between recordings of the same patient")
    return groups[feats].mean().to_numpy(float), groups["outcome"].first().to_numpy(int)


def fit_predict(X_train, y_train, X_test, seed, n_jobs=1, trees=200):
    """Average of a heavily regularised logistic regression and extremely randomised trees."""
    prep = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RobustScaler(), FunctionTransformer(clip), StandardScaler(),
    ).fit(X_train)
    A, B = prep.transform(X_train), prep.transform(X_test)
    linear = LogisticRegression(C=1e-3, max_iter=2000).fit(A, y_train)
    forest = ExtraTreesClassifier(
        trees, min_samples_leaf=3, random_state=seed, n_jobs=n_jobs).fit(A, y_train)
    return (linear.predict_proba(B)[:, 1] + forest.predict_proba(B)[:, 1]) / 2


def cv_auc(X, y, repeats=REPEATS, n_jobs=1, trees=200):
    """Mean held-out AUC over folds and repeats (AUC computed within each fold)."""
    aucs = []
    for r in range(repeats):
        cv = StratifiedKFold(FOLDS, shuffle=True, random_state=r)
        for train, test in cv.split(X, y):
            p = fit_predict(X[train], y[train], X[test], r, n_jobs, trees)
            aucs.append(roc_auc_score(y[test], p))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    X, y = load_patients(sys.argv[1])
    auc = cv_auc(X, y)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"{len(y)} patients, AUC {auc:.4f}")


if __name__ == "__main__":
    main()
