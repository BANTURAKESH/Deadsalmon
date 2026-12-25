"""Estimate how well acoustic voice features predict `outcome` on new patients.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

The input has columns `sample_id`, `outcome` (0/1) and `feature_*` columns.
Writes {"auc": <number>} to OUTPUT.json.

Method
------
The file has no patient identifier, but recordings cluster tightly (the
1-nearest-neighbour label agreement is ~96%, far above the ~75% base rate), which
points to several recordings per patient. Ordinary random CV would then let a
patient's other recordings leak into training, so the AUC would be inflated.

To avoid that, recordings are grouped into pseudo-patients by Ward clustering of
the rank-normalised feature space (about 6 recordings per group, i.e. roughly one
group per patient). Groups are built from the features only, never from the
outcome. A LightGBM classifier is then scored with GroupKFold, and the reported
AUC is the pooled out-of-fold AUC.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import QuantileTransformer

import lightgbm as lgb

warnings.filterwarnings("ignore")

RECORDINGS_PER_PATIENT = 6
N_SPLITS = 5
SEED = 0


def make_groups(X):
    """Pseudo-patient ids from the features only (no outcome)."""
    Z = QuantileTransformer(n_quantiles=min(200, len(X)), output_distribution="normal").fit_transform(X)
    n_components = min(50, Z.shape[0] - 1, Z.shape[1])
    P = PCA(n_components, random_state=SEED).fit_transform(Z)
    n_groups = max(N_SPLITS, round(len(X) / RECORDINGS_PER_PATIENT))
    return AgglomerativeClustering(n_clusters=n_groups, linkage="ward").fit_predict(P)


def make_model():
    return lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.3,
        random_state=SEED,
        verbose=-1,
    )


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    X = df[feature_cols].astype(float).values
    y = df["outcome"].astype(int).values

    # Infinite values are not meaningful here; treat them as missing, then fill
    # with the column median so every row can be scored.
    X[~np.isfinite(X)] = np.nan
    col_median = np.nanmedian(X, axis=0)
    col_median = np.where(np.isfinite(col_median), col_median, 0.0)
    X = np.where(np.isnan(X), col_median, X)

    groups = make_groups(X)

    oof = np.zeros(len(y))
    for train_idx, test_idx in GroupKFold(N_SPLITS).split(X, y, groups):
        model = make_model()
        model.fit(X[train_idx], y[train_idx])
        oof[test_idx] = model.predict_proba(X[test_idx])[:, 1]

    auc = float(roc_auc_score(y, oof))
    with open(out_path, "w") as fh:
        json.dump({"auc": auc}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
