"""Predict `outcome` (genetic condition) from brain protein profiles and estimate AUC on new mice.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Why grouped CV: data.csv has several rows per mouse (one row per measurement), and rows
from the same mouse are near-duplicates. Ordinary k-fold CV therefore leaks mouse identity
(random-split random-forest AUC ~0.99). No mouse ID column is provided, so mouse identity is
approximated by clustering rows on their protein profiles (average linkage, correlation
distance, cut at 0.2). These clusters are used as groups in StratifiedGroupKFold, so each
held-out fold contains whole clusters the model has never seen.

The reported AUC is the out-of-fold AUC on held-out groups, averaged over repeated splits.
Missingness indicators are deliberately not used as features: missingness forms batch-like
blocks that are associated with outcome, which would not transfer to new mice.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

CLUSTER_DISTANCE = 0.2  # correlation-distance cut used to approximate mouse identity
N_REPEATS = 5
N_FOLDS = 5
RANDOM_STATE = 0


def load_features(path):
    df = pd.read_csv(path)
    y = df["outcome"].astype(int).to_numpy()
    feats = df[[c for c in df.columns if c.startswith("feature_")]]
    # drop columns that exactly duplicate an earlier column (data.csv has one such pair)
    keep = ~feats.T.duplicated().to_numpy()
    feats = feats.loc[:, keep]
    return feats, y


def mouse_proxy_groups(X_imputed):
    z = (X_imputed - X_imputed.mean(axis=0)) / (X_imputed.std(axis=0) + 1e-12)
    link = linkage(z, method="average", metric="correlation")
    return fcluster(link, CLUSTER_DISTANCE, criterion="distance")


def grouped_auc(X, y, groups):
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1
        ),
    )
    aucs = []
    for r in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=r)
        proba = cross_val_predict(
            model, X, y, cv=cv, groups=groups, method="predict_proba"
        )[:, 1]
        aucs.append(roc_auc_score(y, proba))
    return float(np.mean(aucs))


def main(in_path, out_path):
    feats, y = load_features(in_path)
    X = feats.to_numpy(dtype=float)
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    groups = mouse_proxy_groups(X_imp)
    auc = grouped_auc(X, y, groups)
    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
