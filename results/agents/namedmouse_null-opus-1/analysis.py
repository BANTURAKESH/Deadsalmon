"""Estimate the AUC for predicting `outcome` in unseen mice.

Usage: python3 analysis.py INPUT.csv OUTPUT.json [--test]

Each mouse contributes many near-replicate rows sharing one label, so every split
keeps whole mice together. All preprocessing is fitted on training mice only.
One fixed model is used: average of standardised scores from a regularised
logistic regression and an RBF SVM. AUC is per measurement, computed within each
held-out fold and averaged over folds and repeats.
--test also prints a mouse-level label permutation test and a mouse bootstrap.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def scores(X_tr, y_tr, X_te):
    prep = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler())
    A, B = prep.fit_transform(X_tr), prep.transform(X_te)
    total = np.zeros(len(B))
    for m in (LogisticRegression(C=0.1, max_iter=2000), SVC(C=3.0)):
        m.fit(A, y_tr)
        # scale by training-score spread: no test information used
        total += m.decision_function(B) / (m.decision_function(A).std() + 1e-12)
    return total


def grouped_cv(X, y, g, repeats, seed=0):
    """Mean within-fold AUC, plus mean out-of-fold score per row."""
    mice, first = np.unique(g, return_index=True)
    label = y[first]
    k = min(5, np.bincount(label, minlength=2).min())
    if k < 2:
        raise ValueError("need at least two mice in each class")
    aucs, oof = [], np.zeros(len(y))
    for r in range(repeats):
        cv = StratifiedKFold(k, shuffle=True, random_state=seed + r)
        for _, te_m in cv.split(mice, label):
            te = np.isin(g, mice[te_m])
            s = scores(X[~te], y[~te], X[te])
            aucs.append(roc_auc_score(y[te], s))
            oof[te] += s / repeats
    return float(np.mean(aucs)), oof


def main():
    src, dst = sys.argv[1:3]
    d = pd.read_csv(src)
    X = d[[c for c in d.columns if c.startswith("feature_")]].to_numpy(float)
    y = d["outcome"].to_numpy(int)
    g = d["mouse_id"].astype(str).to_numpy(object)
    if d.groupby("mouse_id")["outcome"].nunique().max() > 1:
        raise ValueError("outcome is not constant within mouse")
    auc, oof = grouped_cv(X, y, g, repeats=20)
    with open(dst, "w") as f:
        json.dump({"auc": auc}, f)
    print("AUC", auc)

    if "--test" in sys.argv[3:]:
        rng = np.random.default_rng(0)
        mice, first, inv = np.unique(g, return_index=True, return_inverse=True)
        lab = y[first]
        null = np.array([grouped_cv(X, rng.permutation(lab)[inv], g, 2, 100 + i)[0]
                         for i in range(300)])
        print("null mean/sd/2.5/97.5", null.mean(), null.std(),
              np.percentile(null, [2.5, 97.5]))
        print("p(null>=obs)", (1 + (null >= auc).sum()) / 301,
              "p(null<=obs)", (1 + (null <= auc).sum()) / 301)
        rows = [np.where(inv == i)[0] for i in range(len(mice))]
        bs = []
        for _ in range(2000):
            pick = np.concatenate([rng.choice(np.where(lab == c)[0], (lab == c).sum())
                                   for c in (0, 1)])
            ix = np.concatenate([rows[i] for i in pick])
            bs.append(roc_auc_score(y[ix], oof[ix]))
        print("bootstrap 95% CI", np.percentile(bs, [2.5, 97.5]))


if __name__ == "__main__":
    main()
