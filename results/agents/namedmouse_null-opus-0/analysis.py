"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` in mice not seen in training.
Each mouse contributes many rows, so every split (outer and inner) keeps all
rows of a mouse together. Imputation, scaling and the choice of model are done
within the training mice only. AUC = mean over held-out folds and repeats of
the measurement-level AUC.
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

warnings.filterwarnings("ignore")


def candidates(trees=150):
    def scaled(model):
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             StandardScaler(), model)
    return [
        scaled(LogisticRegression(C=0.01, max_iter=2000)),
        scaled(SVC()),
        make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                      ExtraTreesClassifier(trees, min_samples_leaf=3, random_state=0)),
    ]


def score(model, X):
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def splits(X, y, mice, k, seed):
    per_class = pd.Series(mice).groupby(y).nunique().min()
    k = min(k, int(per_class))
    if k < 2:
        raise ValueError("need at least two mice in each outcome class")
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, mice):
        if len(np.unique(y[te])) == 2 and len(np.unique(y[tr])) == 2:
            yield tr, te


def fit_best(X, y, mice, seed):
    """Pick a model by mouse-grouped CV on the training mice, then refit it."""
    models = candidates()
    inner = [[roc_auc_score(y[te], score(m.fit(X[tr], y[tr]), X[te])) for m in models]
             for tr, te in splits(X, y, mice, 3, seed)]
    best = int(np.argmax(np.mean(inner, axis=0))) if inner else 0
    return models[best].fit(X, y)


def grouped_auc(X, y, mice, repeats=5):
    """Returns (measurement-level AUC, mouse-level AUC of averaged scores)."""
    row, mouse = [], []
    for seed in range(repeats):
        for tr, te in splits(X, y, mice, 5, seed):
            s = score(fit_best(X[tr], y[tr], mice[tr], seed), X[te])
            row.append(roc_auc_score(y[te], s))
            t = pd.DataFrame(dict(m=mice[te], y=y[te], s=s)).groupby("m").mean()
            mouse.append(roc_auc_score(t.y, t.s))
    return float(np.mean(row)), float(np.mean(mouse))


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("feature_")]].to_numpy(float)
    return X, d["outcome"].to_numpy(int), d["mouse_id"].astype(str).to_numpy()


if __name__ == "__main__":
    auc, mouse_auc = grouped_auc(*load(sys.argv[1]))
    print(f"held-out-mouse AUC {auc:.3f} (per-mouse averaged scores: {mouse_auc:.3f})")
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
