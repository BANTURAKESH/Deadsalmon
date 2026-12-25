"""Predict `outcome` from gene expression and estimate AUC on new patients.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Design choices (see report.json summary):
- Samples are nested within patients (up to 3 per patient), so every CV split
  is grouped by patient_id. Otherwise the same patient's samples land in both
  train and test folds and the AUC is inflated (naive CV gave ~0.78 on the
  provided data versus ~0.65 when grouped).
- Model: standardize -> keep top-k genes by ANOVA F-test (fit inside each
  training fold) -> L2 logistic regression.
- k is chosen by an inner grouped CV loop, and the outer grouped CV gives the
  reported AUC, so the estimate includes the cost of choosing k.
- AUC = pooled out-of-fold AUC of the outer loop, averaged over repeats of the
  outer split.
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

K_GRID = [10, 30, 100, 300]
C_REG = 0.01
OUTER_SPLITS = 5
OUTER_REPEATS = 3
INNER_SPLITS = 3


def make_model(k):
    return make_pipeline(
        StandardScaler(),
        SelectKBest(f_classif, k=k),
        LogisticRegression(C=C_REG, max_iter=2000),
    )


def splitter(n_splits, seed):
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def select_k(X, y, groups, seed):
    """Pick k by inner grouped CV AUC on the training data only."""
    scores = {}
    for k in K_GRID:
        if k > X.shape[1]:
            continue
        pred = np.zeros(len(y))
        for tr, te in splitter(INNER_SPLITS, seed).split(X, y, groups):
            m = make_model(k).fit(X[tr], y[tr])
            pred[te] = m.predict_proba(X[te])[:, 1]
        scores[k] = roc_auc_score(y, pred)
    return max(scores, key=scores.get)


def nested_auc(X, y, groups):
    """Outer grouped CV with inner selection of k. Returns mean AUC over repeats."""
    aucs = []
    for rep in range(OUTER_REPEATS):
        pred = np.zeros(len(y))
        for tr, te in splitter(OUTER_SPLITS, rep).split(X, y, groups):
            k = select_k(X[tr], y[tr], groups[tr], seed=rep)
            m = make_model(k).fit(X[tr], y[tr])
            pred[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def load(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("no gene_* columns found")
    if "outcome" not in df.columns:
        raise ValueError("no outcome column found")
    df = df.dropna(subset=["outcome"])
    X = df[genes].astype(float).fillna(df[genes].astype(float).mean()).values
    y = df["outcome"].astype(int).values
    if "patient_id" in df.columns:
        groups = df["patient_id"].astype(str).values
    else:
        groups = df["sample_id"].astype(str).values
    return X, y, groups


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y, groups = load(sys.argv[1])
    auc = nested_auc(X, y, groups)
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
