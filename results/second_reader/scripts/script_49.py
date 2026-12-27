"""Predict the genetic-condition outcome from brain protein levels, estimating
AUC on new mice.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Why grouped CV: the file has one row per measurement, not one row per mouse.
Rows from the same mouse are near-duplicates, so a random train/test split
lets the model recognise a mouse it has already seen and inflates the AUC
(on this data, random 5-fold CV gives ~0.94 for logistic regression and
~0.9999 for a random forest). The mouse ID is not in the file, so we
approximate it: rows that are mutual 3-nearest neighbours in standardised
protein space are linked, and the connected components are used as mouse
groups. Each fold holds out whole groups. If the grouping under-merges a mouse,
some leakage remains and the AUC is optimistic; coarser groupings give lower
AUCs (about 0.79-0.93 for this model on this data), so treat the number as
approximate.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.impute import SimpleImputer
from sklearn.metrics import pairwise_distances, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

N_SPLITS = 5
N_REPEATS = 5
GROUP_K = 3  # mutual k-nearest-neighbour links used to approximate mice


def mouse_groups(X):
    """Approximate mouse identity from protein profiles (no labels used).

    Rows that are mutual GROUP_K-nearest neighbours are linked; connected
    components are the groups. Using k=3 merges more than k=2, so folds are
    split more coarsely and the estimate is more conservative.
    """
    Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
    D = pairwise_distances(Z)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :GROUP_K]
    n = X.shape[0]
    A = np.zeros((n, n), dtype=bool)
    rows = np.repeat(np.arange(n), GROUP_K)
    A[rows, nn.ravel()] = True
    _, groups = connected_components(csr_matrix(A & A.T), directed=False)
    return groups


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        xgb.XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.5,
            random_state=0,
            verbosity=0,
        ),
    )


def grouped_cv_auc(X, y, groups):
    """Mean over repeats of the pooled out-of-fold AUC, with held-out mice."""
    aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            model = make_model().fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    X = df[feats].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)

    groups = mouse_groups(X)
    auc = grouped_cv_auc(X, y, groups)

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
