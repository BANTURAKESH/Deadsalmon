"""Estimate the AUC for predicting `outcome` in patients not seen during training.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The data holds several recordings per patient (assumed to be about 3) but no
patient ID. Splitting recordings at random puts the same patient in both the
training and test folds, so the model can recognise the patient and copy the
label. We therefore infer patients by clustering similar recordings (features
only, never the outcome) and keep each cluster within a single fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

RECORDINGS_PER_PATIENT = 3
REPEATS = 5


def infer_patients(features):
    """Cluster recordings into putative patients without using the outcome."""
    ranks = (features.rank() / len(features)).to_numpy()
    # Two-valued columns (e.g. sex) are fixed per patient: never cluster across them.
    binary = [c for c in features if features[c].nunique() == 2]
    if binary:
        blocks = features.groupby(binary).ngroup().to_numpy()
    else:
        blocks = np.zeros(len(features), dtype=int)
    groups = np.zeros(len(features), dtype=int)
    offset = 0
    for block in np.unique(blocks):
        idx = np.flatnonzero(blocks == block)
        k = max(1, round(len(idx) / RECORDINGS_PER_PATIENT))
        if len(idx) > 1:
            tree = linkage(pdist(ranks[idx], "cityblock"), "ward")
            groups[idx] = fcluster(tree, k, "maxclust") + offset
        else:
            groups[idx] = offset + 1
        offset = groups[idx].max()
    return groups


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    y = data["outcome"].to_numpy()
    features = data[[c for c in data.columns if c.startswith("feature_")]]
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median()).fillna(0)
    groups = infer_patients(features)
    X = features.to_numpy()

    n_splits = min(5, *(len(np.unique(groups[y == c])) for c in (0, 1)))
    aucs = []
    for seed in range(REPEATS):
        splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        pred = np.full(len(y), np.nan)
        for train, test in splitter.split(X, y, groups):
            model = ExtraTreesClassifier(
                n_estimators=400, min_samples_leaf=2, random_state=seed, n_jobs=-1
            )
            model.fit(X[train], y[train])
            pred[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))

    with open(output_path, "w") as f:
        json.dump({"auc": float(np.mean(aucs))}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
