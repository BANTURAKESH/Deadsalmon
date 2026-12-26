"""Estimate how well voice-recording features predict `outcome` on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Rows from the same individual are not identified by any column, so they are
recovered approximately from the data: recordings of one person have strongly
correlated acoustic profiles, so rows are clustered on rank correlation of the
features. Each cluster is kept entirely in one cross-validation fold, so rows
from the same person never appear in both training and test data. The reported
AUC is the out-of-fold AUC under that grouped cross-validation, averaged over
several random fold assignments. A random (ungrouped) CV AUC is printed too, for
contrast only; it is inflated by same-person leakage and is not reported.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

warnings.filterwarnings("ignore")

N_REPEATS = 5
N_FOLDS = 5
ROWS_PER_GROUP = 13  # ~4 recordings per person expected; coarser groups reduce leakage


def load(path):
    df = pd.read_csv(path)
    y = df["outcome"].to_numpy().astype(int)
    feat_cols = [c for c in df.columns if c.startswith("feature_")]
    if not feat_cols:
        feat_cols = [c for c in df.columns if c not in ("sample_id", "outcome")]
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    X = X[:, X.std(axis=0) > 0]
    return X, y


def recording_groups(X):
    """Cluster rows that look like recordings of the same person.

    Average-linkage clustering on rank-correlation distance. Deliberately coarse:
    merging two people into one group is safe for leakage control; splitting one
    person across groups is not.
    """
    n = X.shape[0]
    R = np.column_stack([rankdata(X[:, j]) for j in range(X.shape[1])])
    R = (R - R.mean(0)) / R.std(0)
    D = 1.0 - np.corrcoef(R)
    D = np.clip(D, 0.0, None)
    np.fill_diagonal(D, 0.0)
    L = linkage(squareform(D, checks=False), method="average")
    k = max(10, n // ROWS_PER_GROUP)
    return fcluster(L, k, criterion="maxclust")


def make_model():
    return make_pipeline(
        QuantileTransformer(n_quantiles=200, output_distribution="normal"),
        StandardScaler(),
        LogisticRegression(C=0.01, max_iter=2000),
    )


def main(in_path, out_path):
    X, y = load(in_path)
    groups = recording_groups(X)

    grouped_aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        oof = cross_val_predict(make_model(), X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
        grouped_aucs.append(roc_auc_score(y, oof))
    auc = float(np.mean(grouped_aucs))

    # For contrast only: ungrouped CV, which leaks same-person recordings.
    cv_rand = StratifiedKFold(N_FOLDS, shuffle=True, random_state=0)
    oof_rand = cross_val_predict(make_model(), X, y, cv=cv_rand, method="predict_proba")[:, 1]
    print(f"grouped CV AUC (reported): {auc:.4f}  per-repeat: {np.round(grouped_aucs, 3).tolist()}")
    print(f"ungrouped CV AUC (leaky, not reported): {roc_auc_score(y, oof_rand):.4f}")
    print(f"groups: {len(np.unique(groups))}, largest: {np.bincount(groups).max()}")

    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
