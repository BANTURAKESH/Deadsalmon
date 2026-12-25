"""Estimate compound-level ROC AUC from replicate image measurements."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def estimate(data):
    features = data.filter(regex=r"^feature_\d+$").columns
    groups = data.groupby("compound_id")
    if not groups.outcome.nunique().eq(1).all():
        raise ValueError("Expected one outcome per compound")
    x = groups[features].mean().to_numpy()
    y = groups.outcome.first().to_numpy()

    cv = RepeatedStratifiedKFold(
        n_splits=min(5, int(np.unique(y, return_counts=True)[1].min())),
        n_repeats=20, random_state=42
    )
    # Compare scores only within a fold, where both compounds were
    # excluded from the same fit. Weight each positive-negative pair equally.
    aucs, weights = [], []
    for train, test in cv.split(x, y):
        model = make_pipeline(StandardScaler(), RidgeClassifier(alpha=len(train)))
        model.fit(x[train], y[train])
        scores = model.decision_function(x[test])
        aucs.append(roc_auc_score(y[test], scores))
        positives = y[test].sum()
        weights.append(positives * (len(test) - positives))
    return float(np.average(aucs, weights=weights))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
