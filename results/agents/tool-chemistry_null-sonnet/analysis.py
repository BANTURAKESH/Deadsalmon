"""Estimate the AUC for predicting `outcome` from blood features on NEW PEOPLE.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Several rows can be samples from the same person, and no column says which. Rows from one person must
not be split between training and test data, or the model can recognise the person and the AUC is too
high. The grouping is therefore guessed from the features (deadsalmon.find_groups, which never sees
the outcome) and each group is kept within a single fold.

The model and its settings are fixed in advance; nothing is selected or tuned on the outcome.
"""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS = 5
N_REPEATS = 5


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    features = [c for c in data.columns if c.startswith("feature_")]
    X = data[features].to_numpy(dtype=float)
    y = data["outcome"].to_numpy(dtype=int)

    guess = find_groups(X)
    groups = guess.groups

    # Each fold needs both classes, so there can be no more folds than groups holding either class.
    n_splits = min(N_SPLITS, *(len(np.unique(groups[y == label])) for label in (0, 1)))

    aucs = []
    for repeat in range(N_REPEATS):
        folds = StratifiedGroupKFold(n_splits, shuffle=True, random_state=repeat)
        prediction = np.zeros(len(y))
        for train, test in folds.split(X, y, groups):
            models = [
                make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=5000)),
                ExtraTreesClassifier(n_estimators=300, max_features="sqrt", random_state=repeat, n_jobs=1),
            ]
            for model in models:
                model.fit(X[train], y[train])
                prediction[test] += model.predict_proba(X[test])[:, 1] / len(models)
        # Predictions are pooled over the folds of one repeat, then the AUC is averaged over repeats.
        aucs.append(roc_auc_score(y, prediction))

    auc = float(np.mean(aucs))
    print(f"rows={len(y)} groups={len(np.unique(groups))} auc={auc:.3f} "
          f"per repeat={np.round(aucs, 3).tolist()}")
    with open(output_path, "w") as handle:
        json.dump({"auc": auc}, handle)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
