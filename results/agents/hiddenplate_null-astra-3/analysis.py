"""Estimate discrimination within a previously unseen expression group."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut


def expression_groups(x):
    # Three dominant principal components separate four groups in the
    # discovery cohort. Use these only for defining validation splits.
    centered = x - x.mean(axis=0)
    vals, vecs = np.linalg.eigh(centered @ centered.T)
    scores = vecs[:, -3:] * np.sqrt(vals[-3:].clip(min=0))
    return KMeans(4, random_state=42, n_init=20).fit_predict(scores)


def evaluate(x, y, splits):
    aucs = []
    for train, test in splits:
        if np.unique(y[test]).size < 2:
            continue  # No positive-negative pairs in this group.
        # Expression is on a common scale. Fix the penalty in advance
        # at the approximate squared length of a typical sample.
        model = RidgeClassifier(alpha=x.shape[1])
        model.fit(x[train], y[train])
        aucs.append(roc_auc_score(y[test], model.decision_function(x[test])))
    if not aucs:
        raise ValueError("No evaluable folds")
    return aucs


def analyze(frame):
    x = frame.filter(regex=r"^gene_[0-9]+$").to_numpy(dtype=float)
    y = frame["outcome"].to_numpy()
    groups = expression_groups(x)
    splits = LeaveOneGroupOut().split(x, y, groups)
    # Pooling predictions would compare scores from models trained
    # on different proportions of progressors.
    return float(np.mean(evaluate(x, y, splits)))


if __name__ == "__main__":
    auc = analyze(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
        output.write("\n")
