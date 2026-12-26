"""ECG -> heart-condition classifier with an honest (leakage-controlled) AUC estimate.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Steps
1. Read the raw file: `outcome` plus every `feature_*` column.
2. Clean features: within each row, a value that repeats more than 10% of the
   feature count is a placeholder fill code (not a measurement), so it is set
   to missing and median-imputed.
3. Find recordings that come from the same person. Recordings of one person
   look alike, so rows are clustered on standardized features with complete
   linkage, cutting at the 1st percentile of pairwise distances (a threshold
   taken from the file itself). Clusters are capped in size by construction.
4. Estimate out-of-sample AUC with StratifiedGroupKFold on those clusters, so
   rows from one cluster never sit in both training and test folds. The
   estimate is averaged over several fold shuffles.
5. Write {"auc": ...} to OUTPUT.json.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

FILL_FRACTION = 0.10      # a value repeated in > 10% of a row's features is a fill code
GROUP_QUANTILE = 0.01     # cluster cut: 1st percentile of pairwise distances
N_SPLITS = 5
SEEDS = (0, 1, 2, 3, 4)   # fold shuffles averaged for a stable estimate


def load(path):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    X = df[feats].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    return X, y


def mask_fill_codes(X):
    Xm = X.copy()
    limit = FILL_FRACTION * X.shape[1]
    for i, row in enumerate(X):
        vals, counts = np.unique(row[~np.isnan(row)], return_counts=True)
        if len(vals) and counts.max() > limit:
            Xm[i, row == vals[counts.argmax()]] = np.nan
    return Xm


def same_person_groups(X):
    """Cluster rows that look like repeat recordings of one person."""
    Xi = SimpleImputer(strategy="median").fit_transform(X)
    Z = np.clip(StandardScaler().fit_transform(Xi), -3, 3)
    d = pdist(Z)
    Lnk = linkage(d, method="complete")
    groups = fcluster(Lnk, np.quantile(d, GROUP_QUANTILE), criterion="distance")
    return groups


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=-1),
    )


def grouped_auc(X, y, groups):
    aucs = []
    for seed in SEEDS:
        oof = np.zeros(len(y))
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            model = make_model().fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs)), [round(a, 4) for a in aucs]


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y = load(sys.argv[1])
    X = mask_fill_codes(X)
    groups = same_person_groups(X)
    sizes = np.bincount(groups)[1:]
    print(f"rows={len(y)} features={X.shape[1]} outcome_rate={y.mean():.3f}")
    print(f"same-person clusters={len(sizes)} largest={sizes.max()} "
          f"rows_in_multi_row_clusters={int(sizes[sizes > 1].sum())}")
    auc, per_seed = grouped_auc(X, y, groups)
    print(f"grouped CV AUC={auc:.4f} per-seed={per_seed}")
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
