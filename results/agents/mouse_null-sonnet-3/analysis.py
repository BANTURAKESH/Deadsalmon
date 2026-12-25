"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` in mice not seen during training.

The data has repeated measurements per mouse (about 15) but no mouse ID. Rows from
one mouse look alike, so a row-wise split lets a model recognise the mouse and
report a near-perfect AUC. Mice are therefore reconstructed from the protein
values alone (`outcome` is never used for this), and whole mice are held out.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

PER_MOUSE = 15  # measurements per mouse, seen as the dominant cluster size
SEEDS = range(5)


def capped_clusters(E, cap):
    """Average-linkage agglomeration that never builds a group larger than `cap`."""
    n = len(E)
    D = squareform(pdist(E))
    np.fill_diagonal(D, np.inf)
    size = np.ones(n)
    label = np.arange(n)
    while True:
        i, j = divmod(int(np.argmin(D)), n)
        if not np.isfinite(D[i, j]):
            return np.unique(label, return_inverse=True)[1]
        row = (size[i] * D[i] + size[j] * D[j]) / (size[i] + size[j])
        size[i] += size[j]
        label[label == j] = i
        row[size + size[i] > cap] = np.inf
        row[[i, j]] = np.inf
        D[i, :] = D[:, i] = row
        D[j, :] = D[:, j] = np.inf
        # retire slot j
        size[j] = np.inf


def infer_mice(X):
    """Group rows into presumed mice using only the protein values."""
    logX = np.log(X.clip(lower=1e-3))
    logX = logX.sub(logX.median(axis=1), axis=0)  # remove per-sample loading effects
    Z = ((logX - logX.mean()) / logX.std().replace(0, 1)).fillna(0).values
    miss = X.isna()
    Z = np.c_[Z, 3 * miss.loc[:, miss.mean() > 0.05].values]

    n = len(X)
    k = max(10, round(n / PER_MOUSE))
    P = PCA(min(20, n - 1, Z.shape[1]), random_state=0).fit_transform(Z)
    groups = fcluster(linkage(P / np.sqrt(P.std(0)), "ward"), k, "maxclust")
    # Refine: learn the directions that separate the current groups, then regroup.
    for _ in range(6):
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage=0.1)
        E = lda.fit(Z, groups).transform(Z)[:, :45]
        groups = fcluster(linkage(E, "ward"), k, "maxclust")
    return capped_clusters(E, PER_MOUSE)


def candidates():
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000)),
    ])
    grid = [
        {"model": [LogisticRegression(max_iter=5000)], "model__C": [0.003, 0.03, 0.3]},
        {"model": [SVC()], "model__C": [0.3, 3]},
        {"model": [ExtraTreesClassifier(100, random_state=0)], "model__min_samples_leaf": [5]},
    ]
    return pipe, grid


def nested_cv(X, y, groups, seed):
    """Out-of-fold scores; model choice happens inside each training set."""
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    scores = np.zeros(len(y))
    for train, test in outer.split(X, y, groups):
        pipe, grid = candidates()
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=seed)
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner)
        search.fit(X[train], y[train], groups=groups[train])
        best = search.best_estimator_
        if hasattr(best, "predict_proba"):
            s = best.predict_proba(X[test])[:, 1]
        else:
            s = best.decision_function(X[test])
        # rank within fold so different model types can be pooled
        scores[test] = pd.Series(s).rank(pct=True).values
    return scores


def analyse(path):
    df = pd.read_csv(path)
    df = df[df["outcome"].notna()].reset_index(drop=True)
    features = df[[c for c in df.columns if c.startswith("feature_")]]
    y = df["outcome"].astype(int).values
    groups = infer_mice(features)
    X = features.values
    # AUC within each outer fold, weighted by the number of positive/negative pairs
    aucs = []
    all_scores = []
    for seed in SEEDS:
        scores = nested_cv(X, y, groups, seed)
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        num = den = 0.0
        for _, test in outer.split(X, y, groups):
            pairs = y[test].sum() * (len(test) - y[test].sum())
            if pairs:
                num += pairs * roc_auc_score(y[test], scores[test])
                den += pairs
        aucs.append(num / den)
        all_scores.append(scores)
    return float(np.mean(aucs)), aucs, np.mean(all_scores, axis=0), y, groups


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    auc = analyse(sys.argv[1])[0]
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"AUC on unseen mice: {auc:.3f}")
