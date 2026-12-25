"""Estimate how well the protein profile predicts the genetic condition (outcome).

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Features: every column named feature_*; missing values are left to LightGBM's
  native handling (no imputation fitted on the full data).
* Leakage control: rows are grouped before cross-validation. Rows that are
  near-duplicates of each other (single-linkage clustering on standardized
  features, distance threshold 4) are kept in the same fold. Without this, the
  near-identical rows (probably repeated measurements of the same mouse) inflate
  AUC from ~0.78 to ~0.92 under a plain random split.
* Estimate: stratified group 5-fold CV, repeated with 3 seeds. The reported AUC
  is the mean over the repeats of the pooled out-of-fold ROC AUC.

Writes {"auc": <float>} to OUTPUT.json.
"""
import json
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

GROUP_THRESHOLD = 4.0
N_SPLITS = 5
SEEDS = (0, 1, 2)
LGB_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.03,
    num_leaves=15,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    verbose=-1,
    n_jobs=1,
)


def make_groups(X):
    """Cluster rows so near-duplicate rows share a group."""
    Z = X.fillna(X.median())
    Z = StandardScaler().fit_transform(Z)
    return AgglomerativeClustering(
        n_clusters=None, distance_threshold=GROUP_THRESHOLD, linkage="single"
    ).fit_predict(Z)


def grouped_cv_auc(X, y, groups):
    n_splits = min(N_SPLITS, len(np.unique(groups)))
    aucs = []
    for seed in SEEDS:
        oof = np.full(len(y), np.nan)
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            model = lgb.LGBMClassifier(**LGB_PARAMS, random_state=seed)
            model.fit(X.iloc[tr], y[tr])
            oof[te] = model.predict_proba(X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    if not feature_cols:
        raise ValueError("no feature_* columns found")
    X = df[feature_cols].astype(float)
    y = df["outcome"].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        raise ValueError("outcome has only one class; AUC is undefined")

    groups = make_groups(X)
    auc = grouped_cv_auc(X, y, groups)
    print(f"rows={len(y)} features={len(feature_cols)} groups={len(np.unique(groups))} auc={auc:.4f}")

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
