"""Estimate the AUC for predicting `outcome` in mice not seen in training.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Each mouse contributes many measurements, so every split holds out whole mice.
A fixed, untuned ensemble is used, so no model selection inflates the estimate.
AUC is per measurement, averaged over folds and repeated mouse-level splits.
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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPEATS = 10
FOLDS = 5


def ensemble_score(X_tr, y_tr, X_te, seed, trees=200):
    """Fit all preprocessing and models on training mice; score test mice."""
    imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(X_tr)
    X_tr, X_te = imp.transform(X_tr), imp.transform(X_te)
    sc = StandardScaler().fit(X_tr)
    Z_tr, Z_te = sc.transform(X_tr), sc.transform(X_te)
    lr = LogisticRegression(C=0.01, max_iter=3000).fit(Z_tr, y_tr)
    svm = SVC(C=1.0).fit(Z_tr, y_tr)
    et = ExtraTreesClassifier(trees, min_samples_leaf=3, random_state=seed).fit(X_tr, y_tr)
    return (lr.predict_proba(Z_te)[:, 1]
            + 1 / (1 + np.exp(-svm.decision_function(Z_te)))
            + et.predict_proba(X_te)[:, 1]) / 3


def grouped_auc(X, y, mouse, repeats=REPEATS, trees=200):
    """Return mean held-out-mouse AUC and mean out-of-fold score per row."""
    mice = pd.Series(y).groupby(mouse).first()  # one label per mouse
    k = min(FOLDS, int(mice.value_counts().min()))
    aucs, oof = [], np.zeros(len(y))
    for r in range(repeats):
        cv = StratifiedKFold(k, shuffle=True, random_state=r)
        for _, te_m in cv.split(mice.index, mice.values):
            te = np.isin(mouse, mice.index[te_m].to_numpy(dtype=object))
            p = ensemble_score(X[~te], y[~te], X[te], r, trees)
            aucs.append(roc_auc_score(y[te], p))
            oof[te] += p / repeats
    return float(np.mean(aucs)), oof


def load(path):
    df = pd.read_csv(path)
    X = df[[c for c in df.columns if c.startswith("feature_")]].to_numpy(float)
    mouse = df["mouse_id"].astype(str).to_numpy(dtype=object)
    y = df["outcome"].to_numpy(int)
    if pd.Series(y).groupby(mouse).nunique().max() > 1:
        raise ValueError("outcome must be constant within each mouse")
    return X, y, mouse


if __name__ == "__main__":
    X, y, mouse = load(sys.argv[1])
    auc, _ = grouped_auc(X, y, mouse)
    with open(sys.argv[2], "w") as fh:
        json.dump(dict(auc=auc), fh)
