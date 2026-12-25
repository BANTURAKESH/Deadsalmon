#!/usr/bin/env python3
"""Estimate the AUC of a classifier for `outcome` (degraded pump state) from sensor columns.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json
Writes: {"auc": <number>}

Method
------
The file has no timestamp or week column, so "new weeks of operation" cannot be
tested directly. Two validation schemes were considered:

* Random stratified K-fold. This is optimistic here: each reading's nearest
  neighbour shares its label about 97% of the time, so random folds mostly
  score readings that have near-copies in the training folds.
* Grouped K-fold, with groups from unsupervised KMeans clustering of the
  standardised sensors (labels are not used). Whole regions of sensor space are
  held out, which is a stricter stand-in for unseen operating periods.

The reported AUC is the grouped estimate: the mean per-fold AUC, averaged over
several clusterings (different KMeans seeds). The random-split AUC is printed
to stderr as a diagnostic only.

Model: standardised RBF support vector classifier (C=1).
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

N_FOLDS = 5
N_SEEDS = 5
MAX_CLUSTERS = 10
RANDOM_STATE = 0

warnings.filterwarnings("ignore")


def make_model():
    return make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", gamma="scale"))


def fold_aucs(model_factory, X, y, splits):
    """Mean of per-fold AUCs over folds that contain both classes."""
    scores = []
    for tr, te in splits:
        if len(np.unique(y[te])) < 2:
            continue
        model = model_factory()
        model.fit(X[tr], y[tr])
        scores.append(roc_auc_score(y[te], model.decision_function(X[te])))
    return float(np.mean(scores)), len(scores)


def main(inp, outp):
    df = pd.read_csv(inp)
    if "outcome" not in df.columns:
        raise SystemExit("input has no 'outcome' column")
    y = df["outcome"].astype(int).to_numpy()
    feats = [c for c in df.columns if c.startswith("sensor_")]
    if not feats:
        raise SystemExit("input has no sensor_* columns")
    X = df[feats].astype(float)
    X = X.fillna(X.median()).to_numpy()  # no NaNs in the current file; guard for future files
    n = len(y)

    Xs = StandardScaler().fit_transform(X)
    n_clusters = max(N_FOLDS, min(MAX_CLUSTERS, n // 20))

    grouped = []
    for seed in range(N_SEEDS):
        groups = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(Xs)
        splits = list(GroupKFold(n_splits=N_FOLDS).split(X, y, groups))
        auc, used = fold_aucs(make_model, X, y, splits)
        grouped.append(auc)
        print(f"grouped seed={seed} clusters={n_clusters} folds_used={used} mean_fold_auc={auc:.4f}",
              file=sys.stderr)

    # Diagnostic only: random stratified folds (optimistic, see docstring).
    rnd_splits = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                                      random_state=RANDOM_STATE).split(X, y))
    rnd_auc, _ = fold_aucs(make_model, X, y, rnd_splits)
    print(f"diagnostic random-stratified mean_fold_auc={rnd_auc:.4f}", file=sys.stderr)

    auc = float(np.mean(grouped))
    print(f"grouped AUC mean={auc:.4f} sd_across_seeds={np.std(grouped):.4f}", file=sys.stderr)

    with open(outp, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
