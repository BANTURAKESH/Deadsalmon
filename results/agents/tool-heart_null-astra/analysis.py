"""Estimate recording AUC with likely repeat ECGs held out together."""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def estimate(data):
    x = data.filter(regex=r"^feature_").to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    # Use similarity only for blocking. No inferred IDs enter the model.
    groups = find_groups(x).groups
    scores = []
    for seed in range(10):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in folds.split(x, y, groups):
            if np.unique(y[test]).size < 2:
                continue
            if np.unique(y[train]).size < 2:
                scores.append(0.5)
                continue
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=0.001, solver="liblinear", random_state=0),
            )
            model.fit(x[train], y[train])
            # Compare cases and controls scored by the same fitted model.
            scores.append(roc_auc_score(y[test], model.decision_function(x[test])))
    if not scores:
        raise ValueError("No held-out fold has both outcomes")
    return float(np.mean(scores))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output)
