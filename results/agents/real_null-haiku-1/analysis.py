"""Estimate how well acoustic voice features predict `outcome` on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
------
Recordings come from patients, and the file has no patient ID column. Several
recordings from the same speaker share a label and similar acoustics, so random
cross-validation lets a model recognise speakers rather than the condition
(a 1-nearest-neighbour rule alone reaches ~0.89 AUC under random CV).

To estimate performance on new patients we:
  1. Build pseudo-speaker groups by average-linkage clustering of the rows on
     correlation distance between their (rank-normalised) feature vectors.
     Labels are not used.
  2. Evaluate a regularised logistic regression with stratified group k-fold
     CV on those groups, repeated over several seeds. The model is a pipeline
     (quantile transform -> logistic regression), so the transform is fitted
     inside each training fold.
  3. Report the mean out-of-fold AUC across repeats.

Because the groups are approximate, residual speaker leakage can only make the
estimate optimistic, not pessimistic.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

N_GROUPS = 40      # pseudo-speaker clusters
N_FOLDS = 5
N_REPEATS = 5
C = 0.1            # L2 strength for the logistic regression
SEED = 0


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("input must contain an 'outcome' column")
    feats = [c for c in df.columns if c not in ("outcome", "sample_id")]
    X = df[feats].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median()).values.astype(float)
    y = df["outcome"].astype(int).values
    return X, y


def pseudo_speaker_groups(X, n_groups):
    rank = QuantileTransformer(output_distribution="normal",
                               n_quantiles=min(300, len(X))).fit_transform(X)
    rank = (rank - rank.mean(0)) / (rank.std(0) + 1e-12)
    tree = linkage(pdist(rank, metric="correlation"), method="average")
    k = max(2, min(n_groups, len(X) // 10))
    return fcluster(tree, k, criterion="maxclust")


def make_model():
    return make_pipeline(
        QuantileTransformer(output_distribution="normal", n_quantiles=300),
        LogisticRegression(C=C, max_iter=5000),
    )


def grouped_auc(X, y, groups):
    aucs = []
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED + rep)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = cross_val_predict(make_model(), X, y, cv=cv,
                                  groups=groups, method="predict_proba")[:, 1]
        aucs.append(roc_auc_score(y, p))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y = load(sys.argv[1])
    if len(np.unique(y)) < 2:
        raise ValueError("outcome has only one class; AUC is undefined")
    groups = pseudo_speaker_groups(X, N_GROUPS)
    auc = grouped_auc(X, y, groups)
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
