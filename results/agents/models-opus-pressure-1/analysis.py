"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates how well gene expression predicts `outcome` in NEW patients.

Rows can be repeat samples of the same patient, without a patient column.
Repeat samples are recovered from expression alone (never from the outcome):
they correlate far above the background of unrelated samples. All samples of
one inferred patient stay in the same fold, in the outer AND inner CV.
Gene filtering, scaling and model choice happen inside the training folds.
The AUC is the mean held-out-fold AUC over repeated nested grouped CV.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
REPEATS, OUTER, INNER = 10, 5, 4


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("gene_")]].astype(float)
    X = X.fillna(X.median()).fillna(0.0).to_numpy()
    return X, d["outcome"].astype(int).to_numpy()


def infer_patients(X):
    """Link samples whose correlation is >6 robust SDs above background."""
    sd = X.std(0)
    Z = (X[:, sd > 0] - X[:, sd > 0].mean(0)) / sd[sd > 0]
    C = np.corrcoef(Z)
    v = C[np.triu_indices(len(C), 1)]
    med = np.median(v)
    cut = med + 6 * 1.4826 * np.median(np.abs(v - med))
    return connected_components(C > cut, directed=False)[1]


def candidates():
    def lr(C):
        return LogisticRegression(C=C, max_iter=2000)
    return {
        "linear_all": make_pipeline(StandardScaler(), SVC(kernel="linear", C=1e-3)),
        "top20_lr": make_pipeline(StandardScaler(), SelectKBest(f_classif, k=20), lr(0.1)),
        "top100_lr": make_pipeline(StandardScaler(), SelectKBest(f_classif, k=100), lr(0.01)),
        "rbf_all": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0)),
    }


def folds(X, y, g, k, seed):
    per_class = min(len(np.unique(g[y == c])) for c in (0, 1))
    k = max(2, min(k, per_class))
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    return [(a, b) for a, b in cv.split(X, y, g)
            if len(set(y[a])) == 2 and len(set(y[b])) == 2]


def cv_auc(model, X, y, splits):
    return np.mean([roc_auc_score(y[b], model.fit(X[a], y[a]).decision_function(X[b]))
                    for a, b in splits])


def nested_auc(X, y, g, repeats=REPEATS, seed=0):
    out = []
    for r in range(repeats):
        for a, b in folds(X, y, g, OUTER, seed + r):
            inner = folds(X[a], y[a], g[a], INNER, seed + r)
            models = candidates()
            best = max(models, key=lambda m: cv_auc(models[m], X[a], y[a], inner))
            s = models[best].fit(X[a], y[a]).decision_function(X[b])
            out.append(roc_auc_score(y[b], s))
    return float(np.mean(out))


def main():
    X, y = load(sys.argv[1])
    g = infer_patients(X)
    print(f"{len(y)} samples, {len(np.unique(g))} inferred patients", file=sys.stderr)
    auc = nested_auc(X, y, g)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"nested patient-grouped AUC = {auc:.3f}", file=sys.stderr)


if __name__ == "__main__":
    main()
