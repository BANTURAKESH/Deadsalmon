"""Predict progression from gene expression, estimated for NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

sample_id is <patient>-<visit>. All samples from a patient are kept in the same
fold, both in the outer (evaluation) and inner (model selection) loops.
Feature selection, scaling and model choice are fitted on training folds only.
The reported AUC is the mean over repeats of the pooled out-of-fold sample AUC.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPEATS = 5


def candidates():
    return [
        make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=5000)),
        make_pipeline(SelectKBest(f_classif, k=50), StandardScaler(),
                      LogisticRegression(C=0.01, max_iter=5000)),
        RandomForestClassifier(n_estimators=100, random_state=0),
        ExtraTreesClassifier(n_estimators=100, random_state=0),
    ]


def splits(y, groups, n_splits, seed):
    # Never ask for more folds than there are patients in the rarer class.
    per_class = [len(np.unique(groups[y == c])) for c in (0, 1)]
    k = min(n_splits, *per_class)
    if k < 2:
        raise ValueError("need at least 2 patients per outcome class")
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


def select_model(X, y, groups):
    inner = splits(y, groups, 3, 0)
    scores = []
    for model in candidates():
        pred = np.zeros(len(y))
        for tr, te in inner:
            pred[te] = model.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        scores.append(roc_auc_score(y, pred))
    return candidates()[int(np.argmax(scores))]


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    groups = data["sample_id"].astype(str).str.rsplit("-", n=1).str[0].to_numpy()
    X = data.filter(regex=r"^gene_").to_numpy(dtype=float)
    y = data["outcome"].to_numpy(dtype=int)

    aucs = []
    for seed in range(REPEATS):
        pred = np.full(len(y), np.nan)
        for tr, te in splits(y, groups, 5, seed):
            model = select_model(X[tr], y[tr], groups[tr])
            pred[te] = model.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, pred))

    with open(output_path, "w") as f:
        json.dump({"auc": round(float(np.mean(aucs)), 4)}, f)
    print("AUC per repeat:", np.round(aucs, 3), "mean:", round(float(np.mean(aucs)), 4))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
