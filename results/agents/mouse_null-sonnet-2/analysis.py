"""Predict `outcome` from protein levels and estimate the AUC on NEW MICE.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no mouse ID, but each mouse was measured repeatedly (about 15 rows).
A random row split puts the same mouse in train and test, so the model can simply
recognise the mouse and the AUC is near 1. We therefore rebuild the mice from the
protein values and missing-value pattern (labels are NOT used for this) and hold
out whole mice in cross-validation.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROWS_PER_MOUSE = 15
N_REPEATS = 5


def load(path):
    d = pd.read_csv(path)
    y = d["outcome"].to_numpy()
    X = d.filter(like="feature_")
    return np.log(X.clip(lower=1e-6)), y, X.isna().to_numpy()


def similarity_space(L, miss):
    """Robustly scaled proteins plus the pattern of block-missing proteins."""
    iqr = (L.quantile(0.75) - L.quantile(0.25)).replace(0, 1)
    Z = ((L - L.median()) / iqr).fillna(0).clip(-5, 5).to_numpy()
    blocks = miss[:, miss.sum(0) > 2 * ROWS_PER_MOUSE]
    return np.hstack([Z, 4.0 * blocks])


def infer_mice(V0):
    """Balanced clustering (at most ~15 rows each), re-weighted by within-cluster noise."""
    n = len(V0)
    k = int(np.ceil(n / ROWS_PER_MOUSE))
    slots = np.repeat(np.arange(k), int(np.ceil(n / k)))
    V = V0
    for _ in range(4):
        tree = linkage(V, "ward")
        g = fcluster(tree, k, "maxclust") - 1
        for _ in range(50):
            centres = np.array([V[g == j].mean(0) if (g == j).any() else V.mean(0) for j in range(k)])
            _, col = linear_sum_assignment(cdist(V, centres[slots], "sqeuclidean"))
            if np.array_equal(slots[col], g):
                break
            g = slots[col]
        # Noise covariance from small tight clusters, then whiten with it.
        tight = fcluster(tree, max(2, n // 5), "maxclust")
        R = V0.copy()
        for j in np.unique(tight):
            R[tight == j] -= V0[tight == j].mean(0)
        S = R.T @ R / max(1, n - len(np.unique(tight)))
        S = 0.7 * S + 0.3 * np.eye(len(S)) * np.trace(S) / len(S)
        w, U = np.linalg.eigh(S)
        V = V0 @ (U * w ** -0.5) @ U.T
    return g


def rows_are_repeated(V, y):
    """Near-identical rows almost always sharing a label indicates repeated mice."""
    D = cdist(V, V)
    np.fill_diagonal(D, np.inf)
    return np.mean(y[D.argmin(1)] == y) > 0.9


def build_models():
    """Fixed in advance and averaged, so no model is picked on the score we report."""
    def pipe(*steps):
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), *steps)

    return [
        pipe(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
        pipe(StandardScaler(), SVC(C=1.0)),
        pipe(ExtraTreesClassifier(n_estimators=100, random_state=0)),
    ]


def predict(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return 1 / (1 + np.exp(-2 * model.decision_function(X)))


def cross_validate(L, y, groups, seed):
    p = np.zeros(len(y))
    if groups is None:
        splits = StratifiedKFold(10, shuffle=True, random_state=seed).split(L, y)
    else:
        n_folds = min(10, len(np.unique(groups)))
        splits = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(L, y, groups)
    for train, test in splits:
        for m in build_models():
            m.fit(L.iloc[train], y[train])
            p[test] += predict(m, L.iloc[test]) / 3
    return p


def main(inp, out):
    L, y, miss = load(inp)
    V = similarity_space(L, miss)
    groups = infer_mice(V) if rows_are_repeated(V, y) else None
    aucs = [roc_auc_score(y, cross_validate(L, y, groups, s)) for s in range(N_REPEATS)]
    auc = float(np.mean(aucs))
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    if groups is None:
        print("No repeated-measurement structure detected; rows treated as separate mice.")
    else:
        print(f"Inferred {len(np.unique(groups))} mice; held out whole mice.")
    print(f"AUC {auc:.3f} (repeats: {np.round(aucs, 3).tolist()})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
