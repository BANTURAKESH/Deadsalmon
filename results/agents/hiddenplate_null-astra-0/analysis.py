"""Estimate discrimination within previously unseen expression groups."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import pdist, squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import LeaveOneGroupOut, RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def expression_groups(x):
    # Use unlabeled distances only to design splits. No cluster information
    # enters the classifier. Avoid forcing groups on unstructured data.
    distances = pdist(x)
    tree = linkage(distances, method="ward")
    matrix = squareform(distances)
    best, groups = 0.015, None
    for k in range(2, min(11, len(x) // 8 + 1)):
        labels = cut_tree(tree, n_clusters=k).ravel()
        score = silhouette_score(matrix, labels, metric="precomputed")
        if score > best:
            best, groups = score, labels
    return groups


def evaluate(x, y, splits):
    scores = []
    for train, test in splits:
        if len(np.unique(y[test])) < 2 or len(np.unique(y[train])) < 2:
            continue
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(C=0.01, solver="liblinear"))
        model.fit(x[train], y[train])
        scores.append(roc_auc_score(y[test], model.decision_function(x[test])))
    if not scores:
        raise ValueError("No evaluable splits with both outcomes")
    # Compare patients scored by the same model in the same group.
    return float(np.mean(scores))


def analyze(data):
    x = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    groups = expression_groups(x)
    if groups is None:
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
        splits = cv.split(x, y)
    else:
        splits = LeaveOneGroupOut().split(x, y, groups)
    return evaluate(x, y, splits)


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    auc = analyze(pd.read_csv(source))
    with open(destination, "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
        output.write("\n")
