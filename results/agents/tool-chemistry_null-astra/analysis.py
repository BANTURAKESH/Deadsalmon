import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler


def blocks(x):
    # Measurements alone define the validation blocks.
    guess = np.asarray(find_groups(x).groups)
    edges = guess[:, None] == guess
    # Look for additional mutual nearest neighbors after removing dominant
    # variation in detection patterns and concentrations separately.
    median = pd.DataFrame(x).replace(0, np.nan).median().fillna(0).to_numpy()
    for matrix in [(x > 0).astype(float), np.where(x == 0, median, x)]:
        matrix -= matrix.mean(axis=0)
        _, vectors = np.linalg.eigh(matrix @ matrix.T)
        top = vectors[:, -5:]
        similarity = np.corrcoef(matrix - top @ (top.T @ matrix))
        np.fill_diagonal(similarity, -np.inf)
        nearest = similarity.argmax(axis=1)
        i = np.arange(len(x))
        edges[i, nearest] |= nearest[nearest] == i
    return connected_components(edges, directed=False)[1]


def estimate(data):
    x = data.filter(regex=r"^feature_").to_numpy(dtype=float)
    y = data.outcome.to_numpy()
    groups = blocks(x)
    ids = np.unique(groups)
    scores = []
    cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=109)
    levels = np.where(x == 0, np.nan, x)
    for _, held in cv.split(ids):
        test = np.isin(groups, ids[held])
        if min(np.unique(y[t]).size for t in (test, ~test)) < 2:
            continue
        # Model both detection and concentrations with training-only scaling.
        means = np.nansum(levels[~test], axis=0) / np.maximum(
            1, (x[~test] != 0).sum(axis=0))
        features = np.column_stack((np.where(x == 0, means, x), x > 0))
        scaler = StandardScaler().fit(features[~test])
        model = RidgeClassifier(alpha=features.shape[1])
        model.fit(scaler.transform(features[~test]), y[~test])
        pred = model.decision_function(scaler.transform(features[test]))
        scores.append(roc_auc_score(y[test], pred))
    return float(np.mean(scores))


if __name__ == "__main__":
    auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
