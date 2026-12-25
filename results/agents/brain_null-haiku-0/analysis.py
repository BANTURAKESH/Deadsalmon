"""Estimate how well gene expression predicts `outcome` on new patients.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Features: all columns named gene_* (log2 expression, region-centred).
* Samples that look like repeats of the same donor are grouped together.
  The data has no donor ID, and samples from the same person (e.g. several
  brain regions) are highly correlated, so random K-fold CV leaks donor
  identity and inflates AUC (about 0.88 in our first pass). Grouping is done
  unsupervised: average-linkage clustering on correlation distance, cut at
  correlation 0.4. Labels are not used.
* Model: standardise genes + L2 logistic regression (C=1).
* Estimate: stratified group 5-fold CV, repeated over 5 shuffles; the
  reported AUC is the mean held-out fold AUC.

Output: {"auc": <float>} written to OUTPUT.json.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

CORR_CUT = 0.4   # samples with correlation > CORR_CUT (after standardising) share a group
C_REG = 1.0      # L2 strength of the logistic regression
N_SPLITS = 5
N_REPEATS = 5


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("input has no 'outcome' column")
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("input has no gene_* columns")
    X = df[genes].to_numpy(dtype=float)
    y = df["outcome"].to_numpy().astype(int)
    if np.isnan(X).any():
        raise ValueError("gene columns contain missing values")
    return X, y


def donor_groups(X, cut=CORR_CUT):
    """Unsupervised grouping of near-duplicate samples (no labels used)."""
    if len(X) < 2:
        return np.arange(len(X))
    Z = StandardScaler().fit_transform(X)
    D = 1.0 - np.corrcoef(Z)
    D = np.clip(D, 0.0, 2.0)
    np.fill_diagonal(D, 0.0)
    L = linkage(squareform(D, checks=False), method="average")
    return fcluster(L, t=1.0 - cut, criterion="distance")


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))


def grouped_auc(X, y, groups, n_repeats=N_REPEATS):
    n_groups = len(np.unique(groups))
    n_splits = min(N_SPLITS, n_groups)
    if n_splits < 2 or len(np.unique(y)) < 2:
        raise ValueError("need at least 2 groups and both outcome classes")
    scores = []
    for seed in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) < 2:
                continue
            m = model().fit(X[tr], y[tr])
            scores.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(scores))


def main(inp, outp):
    warnings.filterwarnings("ignore")
    X, y = load(inp)
    groups = donor_groups(X)
    auc = grouped_auc(X, y, groups)
    with open(outp, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    return auc


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    print("grouped CV AUC:", main(sys.argv[1], sys.argv[2]))
