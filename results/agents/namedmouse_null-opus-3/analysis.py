"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` in mice the model has never seen.

Rows from one mouse are near-replicates sharing one label, so every split (outer
evaluation and inner model selection) keeps each mouse entirely on one side.
Imputation, scaling and model choice are all fitted on training mice only.
The AUC is per measurement, averaged over the test folds of repeated 5-fold CV.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPEATS = 5


def candidates():
    def scaled(model):
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             StandardScaler(), model)
    models = [scaled(LogisticRegression(C=c, max_iter=1000)) for c in (0.001, 0.01, 0.1, 1.0)]
    models.append(scaled(SVC(C=3)))
    models.append(scaled(ExtraTreesClassifier(100, min_samples_leaf=2, random_state=0)))
    return models


def score(model, X):
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def folds(X, y, groups, k, seed):
    """Mouse-disjoint folds in which both sides contain both classes."""
    mice = pd.DataFrame({"g": groups, "y": y}).drop_duplicates()
    k = max(2, min(k, int(mice.groupby("y").g.nunique().min())))
    for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, groups):
        if len(np.unique(y[tr])) == 2 and len(np.unique(y[te])) == 2:
            yield tr, te


def fit_best(X, y, groups, seed):
    """Choose a candidate by mouse-grouped CV on the training mice, then refit it."""
    splits = list(folds(X, y, groups, 4, seed))
    models = candidates()
    means = [np.mean([roc_auc_score(y[te], score(m.fit(X[tr], y[tr]), X[te]))
                      for tr, te in splits]) for m in models]
    return models[int(np.argmax(means))].fit(X, y)


def nested_auc(X, y, groups, repeats=REPEATS):
    aucs = []
    for seed in range(repeats):
        for tr, te in folds(X, y, groups, 5, seed):
            model = fit_best(X[tr], y[tr], groups[tr], seed)
            aucs.append(roc_auc_score(y[te], score(model, X[te])))
    return float(np.mean(aucs))


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("feature_")]].to_numpy(float)
    return X, d["outcome"].to_numpy(int), d["mouse_id"].astype(str).to_numpy()


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    auc = nested_auc(*load(sys.argv[1]))
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": auc}, fh)
    print("AUC on unseen mice: %.3f" % auc)
