"""Estimate how well cell-image features predict compound outcome on NEW compounds.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Random K-fold CV overstates performance here: the file contains many near-duplicate
  rows (replicate samples of the same compound) and there is no compound ID column.
  Random splits put replicates of one compound in both train and test, which inflates AUC
  (1-nearest-neighbour label agreement is ~0.85, and random-split SVM AUC is ~0.80).
* To approximate "new compounds", rows are grouped by average-linkage clustering on
  correlation distance (1 - r, cut at 0.3) of rank-normalised features. Labels are not used.
* A classifier (rank-normalise -> standardise -> RBF SVM) is evaluated with
  StratifiedGroupKFold so that each test fold contains compound groups unseen in training.
  The AUC is the mean fold AUC, averaged over 3 repeated group-splits.

Output: {"auc": <grouped-CV AUC estimate>} written to OUTPUT.json.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score

GROUP_DISTANCE = 0.3   # average-linkage cut on (1 - correlation)
N_SPLITS = 5
N_REPEATS = 3


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("input must contain an 'outcome' column")
    feat_cols = [c for c in df.columns if c.startswith("feature_")]
    if not feat_cols:
        feat_cols = [c for c in df.columns if c not in ("sample_id", "outcome")]
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").values.astype(float)
    X = SimpleImputer(strategy="median").fit_transform(X)
    y = df["outcome"].astype(int).values
    return X, y


def make_groups(X):
    """Cluster near-duplicate rows (likely replicates of one compound) without using labels."""
    Z = StandardScaler().fit_transform(
        QuantileTransformer(output_distribution="normal", n_quantiles=200).fit_transform(X)
    )
    Z = np.nan_to_num(Z)
    C = np.corrcoef(Z)
    D = 1.0 - C
    np.fill_diagonal(D, 0.0)
    D = np.clip((D + D.T) / 2.0, 0.0, None)
    L = linkage(squareform(D, checks=False), method="average")
    return fcluster(L, t=GROUP_DISTANCE, criterion="distance")


def make_model():
    return make_pipeline(
        QuantileTransformer(output_distribution="normal", n_quantiles=200),
        StandardScaler(),
        SVC(C=1.0),
    )


def grouped_auc(X, y, groups):
    fold_aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) < 2:
                continue
            model = make_model().fit(X[tr], y[tr])
            scores = model.decision_function(X[te])
            fold_aucs.append(roc_auc_score(y[te], scores))
    if not fold_aucs:
        raise RuntimeError("no valid CV folds; check the labels and group structure")
    return float(np.mean(fold_aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]
    X, y = load(in_path)
    groups = make_groups(X)
    auc = grouped_auc(X, y, groups)
    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
