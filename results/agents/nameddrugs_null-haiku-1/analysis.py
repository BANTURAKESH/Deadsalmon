"""Predict compound outcome (inhibitor=1 vs receptor=0) from cell-image features.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimate: out-of-fold ROC AUC under compound-grouped cross-validation.
Every compound's samples are kept in the same fold, so the model is always
scored on compounds it has never seen. This matters because the file has
several samples per compound and the outcome is constant within a compound;
a plain random split would leak compound identity and inflate the AUC.

Model (fixed in advance, not tuned on this data):
    StandardScaler -> LogisticRegression(C=0.01, L2)
The AUC is pooled over all out-of-fold predictions and averaged over
REPEATS different group-fold assignments to reduce split-to-split noise.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPEATS = 10
N_SPLITS = 5
C = 0.01


def load(path):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    X = df[feats].astype(float).values
    # Guard against missing/infinite values: impute with column medians.
    X = np.where(np.isfinite(X), X, np.nan)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isnan(X), med, X)
    y = df["outcome"].astype(int).values
    groups = df["compound_id"].astype(str).values
    return X, y, groups


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def grouped_oof_auc(X, y, groups, seed):
    """Pooled out-of-fold AUC for one group-fold assignment."""
    n_splits = min(N_SPLITS, len(np.unique(groups)))
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y, groups):
        m = make_model()
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof)


def estimate_auc(X, y, groups, repeats=REPEATS):
    aucs = [grouped_oof_auc(X, y, groups, seed) for seed in range(repeats)]
    return float(np.mean(aucs))


def main(argv):
    if len(argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    warnings.filterwarnings("ignore")
    X, y, groups = load(argv[1])
    auc = estimate_auc(X, y, groups)
    with open(argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main(sys.argv)
