"""Estimate how well acoustic voice features predict `outcome` on new patients.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

INPUT.csv has columns: sample_id, outcome (0/1), feature_0001 ... feature_0753.
Writes OUTPUT.json = {"auc": <float>}.

Method
------
Random k-fold CV is not a fair estimate for new patients: the file has no patient
id, and several recordings of the same speaker would land in both training and
test folds, so the model can match a speaker rather than learn the condition.
To reduce that, recordings are grouped by similarity (average-linkage clustering
on rank-normalised features, distance threshold 25) and whole groups are held out
together (StratifiedGroupKFold). The reported AUC is the mean over 3 repeats of
out-of-fold AUC from a LightGBM classifier.

Diagnostics (random-CV AUC, logistic regression, grouping stats) go to stderr.
"""
import json
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")

GROUP_THRESHOLD = 25.0
N_SPLITS = 5
N_REPEATS = 3


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def make_model():
    return lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        min_child_samples=10,
        verbose=-1,
        random_state=0,
    )


def oof_predictions(X, y, splits, make):
    pred = np.zeros(len(y))
    for tr, te in splits:
        m = make()
        m.fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1]
    return pred


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    y = df["outcome"].to_numpy().astype(int)
    feat_cols = [c for c in df.columns if c not in ("sample_id", "outcome")]
    X = df[feat_cols].to_numpy(dtype=float)
    if np.isnan(X).any():
        col_median = np.nanmedian(X, axis=0)
        idx = np.where(np.isnan(X))
        X[idx] = np.take(col_median, idx[1])
    if len(np.unique(y)) < 2:
        raise ValueError("outcome has only one class; AUC is undefined")

    # Grouping space: rank-normalised features so no column dominates by scale.
    Z = QuantileTransformer(n_quantiles=min(200, len(y)), output_distribution="normal").fit_transform(X)
    groups = AgglomerativeClustering(
        n_clusters=None, distance_threshold=GROUP_THRESHOLD, linkage="average"
    ).fit(Z).labels_
    sizes = np.bincount(groups)
    n_groups = len(sizes)
    log(f"groups: {n_groups} clusters, largest {sizes.max()} (of {len(y)} recordings)")

    # Use grouped CV when the grouping is usable; otherwise fall back to plain CV and say so.
    grouped_ok = n_groups >= N_SPLITS and sizes.max() <= 0.5 * len(y)
    if not grouped_ok:
        log("grouping degenerate; falling back to stratified CV (estimate may be optimistic)")

    aucs = []
    for seed in range(N_REPEATS):
        if grouped_ok:
            cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
            splits = list(cv.split(X, y, groups))
        else:
            cv = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed)
            splits = list(cv.split(X, y))
        pred = oof_predictions(X, y, splits, make_model)
        aucs.append(roc_auc_score(y, pred))
    auc = float(np.mean(aucs))
    log(f"grouped-CV LightGBM AUC per repeat: {np.round(aucs, 3).tolist()} mean {auc:.3f}")

    # Diagnostics only (not in the output): what random CV and a linear model give.
    rand_splits = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=0).split(X, y))
    rand_auc = roc_auc_score(y, oof_predictions(X, y, rand_splits, make_model))
    log(f"random-CV LightGBM AUC (optimistic, same speakers may leak): {rand_auc:.3f}")
    lin = lambda: make_pipeline(
        QuantileTransformer(n_quantiles=min(200, len(y)), output_distribution="normal"),
        LogisticRegression(C=0.05, max_iter=2000),
    )
    lin_pred = np.zeros(len(y))
    for tr, te in (StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=0).split(X, y, groups)
                   if grouped_ok else StratifiedKFold(N_SPLITS, shuffle=True, random_state=0).split(X, y)):
        m = lin().fit(X[tr], y[tr])
        lin_pred[te] = m.predict_proba(X[te])[:, 1]
    log(f"grouped-CV logistic regression AUC: {roc_auc_score(y, lin_pred):.3f}")

    with open(out_path, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
