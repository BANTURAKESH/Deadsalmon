"""Estimate new-person ROC AUC with inferred repeat-sample groups."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


def infer_groups(x):
    # Only for split construction. Partial correlations downweight broad
    # patterns shared by many samples, revealing unusually close pairs.
    detected = x[x != 0]
    floor = np.percentile(detected, 1) if detected.size else 0
    z = StandardScaler().fit_transform(np.where(x == 0, floor, x))
    gram = z @ z.T / z.shape[1]
    precision = np.linalg.inv(gram + 0.1 * np.eye(len(x)))
    scale = np.sqrt(precision.diagonal())
    similarity = -precision / np.outer(scale, scale)
    nearest = similarity.argmax(axis=1)
    # Include one-way matches conservatively, even if this merges people.
    links = np.zeros_like(similarity, dtype=bool)
    links[np.arange(len(x)), nearest] = similarity.max(axis=1) > 0
    return connected_components(links, directed=False)[1]


def predict(train, labels, test):
    # Nondetections are below the measured range on the log scale.
    detected = train[train != 0]
    floor = np.percentile(detected, 1) if detected.size else 0
    scaler = StandardScaler()
    a = scaler.fit_transform(np.where(train == 0, floor, train))
    b = scaler.transform(np.where(test == 0, floor, test))
    # Linear ridge classifier in dual form, with a centered binary target.
    kernel = a @ a.T / a.shape[1]
    weights = np.linalg.solve(kernel + np.eye(len(a)), labels - labels.mean())
    return (b @ a.T / a.shape[1]) @ weights


def estimate(x, y, groups):
    scores = []
    for seed in range(20):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in cv.split(x, y, groups):
            if np.unique(y[test]).size < 2:
                continue
            scores.append(roc_auc_score(y[test], predict(x[train], y[train], x[test])))
    return float(np.mean(scores))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    x = data.filter(regex=r"^feature_\d+$").fillna(0).to_numpy(dtype=float)
    y = data["outcome"].to_numpy(dtype=int)
    auc = estimate(x, y, infer_groups(x))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
