"""Mouse-level cross-validated AUC for predicting `outcome` from protein levels.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Each mouse contributes about 15 rows but the file has no mouse ID. Mice are reconstructed from
the features alone (never the outcome) and kept whole in cross-validation. All preprocessing for
the classifier is fitted inside the training folds. The model is fixed: no tuning, no selection.
"""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROWS_PER_MOUSE = 15
COARSEN = 0.8  # fewer clusters than mice: joining two mice is harmless, splitting one leaks
REPEATS = 10


def find_mice(X, coarsen=COARSEN):
    first = np.asarray(find_groups(X).groups)
    n, p = X.shape
    k = max(5, int(round(coarsen * n / ROWS_PER_MOUSE)))
    if len(np.unique(first)) == n or k >= n:
        return first  # no repeated measurements detected
    ranks = (X.rank() - 0.5) / X.notna().sum().clip(lower=1)
    R = pd.DataFrame(stats.norm.ppf(ranks)).fillna(0.0)
    missing = 3.0 * X.isna().to_numpy(float)  # missingness is largely shared within a mouse
    groups = first
    for _ in range(4):
        # Whiten by within-mouse covariance, so that repeats of one mouse pull together.
        size = pd.Series(groups).groupby(groups).transform("size").to_numpy()
        keep = (size >= 10) & (size <= 20)
        if keep.sum() < 2 * p:
            keep = size >= 2
        C = (R - R.groupby(groups).transform("mean")).to_numpy()[keep]
        W = C.T @ C / max(1, keep.sum() - len(np.unique(groups[keep])))
        W = 0.9 * W + 0.1 * np.trace(W) / p * np.eye(p)
        Z = R.to_numpy() @ np.linalg.cholesky(np.linalg.inv(W))
        tree = linkage(np.hstack([Z, missing]), "ward")
        groups = fcluster(tree, max(5, round(n / ROWS_PER_MOUSE)), "maxclust")
    return fcluster(tree, k, "maxclust")


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000),
    )


def cv_auc(X, y, groups, model=make_model, repeats=REPEATS):
    X = X.to_numpy(float)
    aucs = []
    for seed in range(repeats):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for tr, te in folds.split(X, y, groups):
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                continue
            m = model().fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs))


def main():
    data = pd.read_csv(sys.argv[1])
    X = data[[c for c in data.columns if c.startswith("feature_")]]
    y = data["outcome"].to_numpy(int)
    auc = cv_auc(X, y, find_mice(X))
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main()
