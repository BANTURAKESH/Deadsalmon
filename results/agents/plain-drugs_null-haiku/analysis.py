"""Does the cell-image feature profile predict compound type (inhibitor=1 vs receptor=0)?

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Writes {"auc": <float>} where auc is the out-of-fold ROC AUC on held-out groups of
similar samples. The file has no compound identifier, so samples are grouped by
hierarchical clustering on their feature profiles; holding out whole clusters
approximates scoring on compounds not seen in training and removes the
optimism from near-duplicate replicates that plain random CV would reward.
"""
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import AgglomerativeClustering
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

SEED = 0
SAMPLES_PER_GROUP = 6  # ~6 samples per feature-similarity group


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise SystemExit("input has no 'outcome' column")
    feats = [c for c in df.columns if c.startswith("feature_")]
    X = df[feats].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).fillna(0.0).values.astype(float)
    y = df["outcome"].astype(int).values
    return X, y


def rank_scale(X):
    # Rank-based transform: immune to the ~1e17 overflow values present in some columns.
    return QuantileTransformer(n_quantiles=min(200, len(X)),
                               output_distribution="normal",
                               random_state=SEED).fit_transform(X)


def make_groups(Xq):
    Z = StandardScaler().fit_transform(Xq)
    n_groups = max(2, len(Z) // SAMPLES_PER_GROUP)
    return AgglomerativeClustering(n_clusters=n_groups, linkage="average",
                                   metric="correlation").fit_predict(Z)


def fit_predict(Xtr, ytr, Xte):
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    lr.fit(Xtr, ytr)
    gb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                            random_state=SEED, verbose=-1)
    gb.fit(Xtr, ytr)
    # Average within-sample ranks of the two models' scores.
    p_lr = lr.predict_proba(Xte)[:, 1]
    p_gb = gb.predict_proba(Xte)[:, 1]
    return (rankdata(p_lr) + rankdata(p_gb)) / (2 * len(Xte))


def grouped_oof_auc(Xq, y, groups):
    oof = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, te in cv.split(Xq, y, groups):
        oof[te] = fit_predict(Xq[tr], y[tr], Xq[te])
    return roc_auc_score(y, oof)


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y = load(sys.argv[1])
    Xq = rank_scale(X)
    groups = make_groups(Xq)
    auc = grouped_oof_auc(Xq, y, groups)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": float(round(auc, 4))}, f)


if __name__ == "__main__":
    main()
