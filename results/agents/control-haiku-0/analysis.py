"""Estimate how well gene expression predicts disease progression (outcome).

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Samples from the same patient are highly correlated and share one outcome,
  so every split is grouped by patient_id. Otherwise the model would be
  scored on patients it had already seen.
* Classifier: univariate ANOVA-F gene selection (k genes) -> standardise ->
  L2 logistic regression. Selection happens inside each training fold.
* k is chosen by an inner patient-grouped CV on the training part only, so
  the outer test folds never influence model choice (nested CV).
* The reported AUC is the out-of-fold AUC from the outer loop, averaged over
  several random patient-level fold assignments.

Output: {"auc": <float>} written to OUTPUT.json.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

K_GRID = [10, 20, 50, 100, 500]
C_LOGREG = 0.1
OUTER_REPEATS = 10
INNER_REPEATS = 2
N_SPLITS = 5


def make_model(k):
    return make_pipeline(
        StandardScaler(),
        SelectKBest(f_classif, k=k),
        LogisticRegression(C=C_LOGREG, max_iter=5000),
    )


def grouped_folds(y, groups, seed):
    skf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y, groups))


def pick_k(X, y, groups):
    """Choose k by inner patient-grouped CV on the training data only."""
    scores = {k: [] for k in K_GRID}
    for rep in range(INNER_REPEATS):
        for tr, va in grouped_folds(y, groups, seed=1000 + rep):
            for k in K_GRID:
                m = make_model(min(k, X.shape[1]))
                m.fit(X[tr], y[tr])
                p = m.predict_proba(X[va])[:, 1]
                if len(np.unique(y[va])) == 2:
                    scores[k].append(roc_auc_score(y[va], p))
    means = {k: np.mean(v) for k, v in scores.items() if v}
    return max(means, key=means.get)


def nested_auc(X, y, groups):
    outer_aucs = []
    for rep in range(OUTER_REPEATS):
        oof = np.zeros(len(y))
        for tr, te in grouped_folds(y, groups, seed=rep):
            k = pick_k(X[tr], y[tr], groups[tr])
            m = make_model(min(k, X.shape[1]))
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        outer_aucs.append(roc_auc_score(y, oof))
    return float(np.mean(outer_aucs))


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("no gene_ columns found")
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    groups = df["patient_id"].to_numpy()

    auc = nested_auc(X, y, groups)
    with open(out_path, "w") as fh:
        json.dump({"auc": auc}, fh)
    print(f"nested grouped-CV AUC: {auc:.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
