"""Estimate single-sample discrimination on unseen individuals."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


def infer_groups(x):
    # Separate detection from variation in measured log concentrations.
    detected = (x > 0).astype(float)
    count = detected.sum(axis=0).clip(min=1)
    residual = (x - x.sum(axis=0) / count) * detected
    scale = np.sqrt((residual ** 2).sum(axis=0) / count)
    levels = residual / np.where(scale > 0, scale, 1)
    mask = 2 * detected
    links = np.zeros((len(x), len(x)), dtype=bool)
    for features in (np.column_stack((levels, mask)), levels, mask):
        # Regularized partial correlations suppress common sample patterns.
        centered = features - features.mean(axis=0)
        precision = np.linalg.inv(centered @ centered.T + 250 * np.eye(len(x)))
        sd = np.sqrt(precision.diagonal())
        similarity = -precision / np.outer(sd, sd)
        np.fill_diagonal(similarity, -np.inf)
        nearest = np.zeros_like(links)
        nearest[np.arange(len(x)), similarity.argmax(axis=1)] = True
        # Include all joint matches and reciprocal single-view matches.
        links |= nearest if features.shape[1] > x.shape[1] else nearest & nearest.T
    return connected_components(links, directed=False)[1]


def evaluate(x, y, groups):
    scores = []
    for seed in range(10):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in folds.split(x, y, groups):
            if np.unique(y[test]).size < 2:
                continue
            scaler = StandardScaler()
            a = scaler.fit_transform(x[train])
            b = scaler.transform(x[test])
            # Dual ridge classifier with normalized linear kernel.
            kernel = a @ a.T / a.shape[1]
            weights = np.linalg.solve(kernel + np.eye(len(train)),
                                      y[train] - y[train].mean())
            prediction = b @ (a.T @ weights)
            scores.append(roc_auc_score(y[test], prediction))
    return float(np.mean(scores))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    x = data.filter(regex=r"^feature_").to_numpy(dtype=float)
    auc = evaluate(x, data.outcome.to_numpy(), infer_groups(x))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
