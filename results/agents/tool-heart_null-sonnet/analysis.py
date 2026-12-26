"""Predict `outcome` from ECG features and estimate the AUC on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

There is no patient ID, and many recordings closely resemble others (probably the same
person recorded again). Such recordings are grouped from the features alone, and a group
is never split between training and test data. The model and its settings are fixed in
advance; nothing is selected or tuned on the outcomes.
"""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

REPEATS, FOLDS, TREES = 10, 10, 200


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    X = data.filter(regex=r"^feature_")
    y = data["outcome"].to_numpy()
    groups = find_groups(X).groups
    n_groups = len(np.unique(groups))
    folds = min(FOLDS, n_groups, np.bincount(y).min())

    aucs = []
    for seed in range(REPEATS):
        split = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        predicted = np.full(len(y), np.nan)
        for train, test in split.split(X, y, groups):
            model = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                ExtraTreesClassifier(TREES, max_features="sqrt", random_state=seed, n_jobs=-1),
            )
            model.fit(X.iloc[train], y[train])
            predicted[test] = model.predict_proba(X.iloc[test])[:, 1]
        aucs.append(roc_auc_score(y, predicted))

    auc = float(np.mean(aucs))
    print(f"rows={len(y)} groups={n_groups} AUC={auc:.3f} (repeat range {min(aucs):.3f}-{max(aucs):.3f})")
    with open(output_path, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
