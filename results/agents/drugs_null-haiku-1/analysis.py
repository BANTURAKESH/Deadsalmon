"""Predict compound outcome (inhibitor=1 vs receptor=0) from cell-image features.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Steps
1. Load the CSV; keep `outcome` and the `feature_*` columns (sample_id is ignored).
2. Mask corrupt feature values: any value with |x| > 1000 is set to NaN. (In data.csv
   this hits feature_0271, where 421 rows hold values around 1e18 while the rest lie
   in [-1.2, 1.2], and one value in feature_0048.)
3. Group samples into near-duplicate clusters: average-linkage clustering on
   per-column ranks with correlation distance, cut at 0.1 (i.e. |r| >= 0.9 between
   rows). Such clusters are almost always replicates of one compound (label purity
   ~0.99 in data.csv), so they are kept on one side of each split. Without this,
   random CV leaks replicate information and overstates AUC (0.87 vs 0.70 with
   coarser grouping).
4. Estimate out-of-sample AUC with 5-fold stratified group CV, LightGBM classifier
   (tree models ignore monotone rescaling and handle NaN natively).
   The reported AUC is the pooled out-of-fold AUC, averaged over 3 repeats with
   different fold assignments.

Writes {"auc": <float>} to OUTPUT.json. Diagnostics go to stdout.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import lightgbm as lgb

warnings.filterwarnings("ignore")

CORRUPT_ABS = 1000.0       # |value| above this is treated as corrupt and set to NaN
CLUSTER_CUT = 0.1          # correlation distance cut -> |r| >= 0.9 groups
N_SPLITS = 5
N_REPEATS = 3


def load_features(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise SystemExit("input has no 'outcome' column")
    feat_cols = [c for c in df.columns if c.startswith("feature_")]
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = df["outcome"].astype(int).to_numpy()
    return X, y, feat_cols


def mask_corrupt(X):
    # Absolute bound: the features are on a unit-like scale (normal values lie within
    # about +-25 in data.csv). Relative (median/IQR) bounds fail when a column is
    # mostly corrupt, as feature_0271 is, so they are not used.
    X = X.copy()
    bad = np.abs(X) > CORRUPT_ABS
    bad = np.nan_to_num(bad, nan=False).astype(bool)
    n_bad = int(bad.sum())
    X[bad] = np.nan
    return X, n_bad, np.where(bad.any(axis=0))[0]


def rank_fill(X):
    """Per-column ranks (robust to outliers); missing values get the median rank."""
    R = np.empty_like(X)
    for j in range(X.shape[1]):
        col = X[:, j]
        ok = ~np.isnan(col)
        r = np.full(col.shape, (ok.sum() + 1) / 2.0)
        if ok.any():
            r[ok] = rankdata(col[ok])
        R[:, j] = r
    return R


def replicate_groups(X):
    R = rank_fill(X)
    Z = R - R.mean(axis=0)
    Z = Z / np.where(Z.std(axis=0) > 0, Z.std(axis=0), 1.0)
    Lk = linkage(Z, method="average", metric="correlation")
    return fcluster(Lk, CLUSTER_CUT, criterion="distance")


def make_model(seed):
    return lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        random_state=seed,
        verbose=-1,
        n_jobs=2,
    )


def grouped_cv_auc(X, y, groups):
    aucs = []
    for rep in range(N_REPEATS):
        oof = np.zeros(len(y))
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=rep)
        for tr, te in cv.split(X, y, groups):
            m = make_model(rep).fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs)), [float(a) for a in aucs]


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    X, y, feat_cols = load_features(in_path)
    X, n_bad, bad_cols = mask_corrupt(X)
    print(f"rows={len(y)} features={len(feat_cols)} class1={y.mean():.3f}")
    print(f"masked corrupt values: {n_bad} in columns {[feat_cols[j] for j in bad_cols]}")

    groups = replicate_groups(X)
    sizes = np.bincount(groups)[1:]
    print(f"replicate groups: {len(sizes)} (max size {sizes.max()}, singletons {(sizes == 1).sum()})")

    auc, per_repeat = grouped_cv_auc(X, y, groups)
    print(f"grouped CV AUC: {auc:.4f} (repeats: {[round(a, 4) for a in per_repeat]})")

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
