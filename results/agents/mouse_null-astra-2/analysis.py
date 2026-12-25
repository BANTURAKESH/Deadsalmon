"""Grouped validation for repeated mouse protein measurements."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def infer_mice(x):
    # Many distinct missingness patterns occur exactly 15 times.
    # Estimate within-mouse variation from those candidate replicates.
    size = 15
    pattern = x.isna().groupby(list(x.columns)).ngroup()
    anchors = pattern.map(pattern.value_counts()) == size
    a = x.loc[:, x.isna().mean() < .05]
    z = a.fillna(a.mean()).to_numpy()
    if anchors.sum() >= 3 * size:
        w = a[anchors] - a[anchors].groupby(pattern).transform("mean")
        cov = w.fillna(0).cov().to_numpy()
    else:
        cov = np.diag(z.var(axis=0))
    cov = cov + np.diag(.01 * cov.diagonal() + 1e-8)
    t = np.linalg.solve(np.linalg.cholesky(cov), (z - z.mean(0)).T).T

    def cut(node):
        if node.count <= size:
            return [node.pre_order()]
        return cut(node.left) + cut(node.right)

    parts = cut(to_tree(linkage(t, method="ward")))
    if len(x) % size:
        groups = np.empty(len(x), dtype=int)
        for i, part in enumerate(parts):
            groups[part] = i
        return groups

    # Complete fragmented clusters using equal-capacity nearest centers.
    k = len(x) // size
    centers = np.array([t[i].mean(0) for i in
                        sorted(parts, key=len, reverse=True)[:k]])
    previous = None
    for _ in range(10):
        costs = cdist(t, centers, "sqeuclidean")
        _, slots = linear_sum_assignment(costs.repeat(size, axis=1))
        groups = slots // size
        if np.array_equal(groups, previous):
            break
        previous = groups
        centers = np.array([t[groups == i].mean(0) for i in range(k)])
    return groups


def estimate(x, y):
    groups = infer_mice(x)
    scores = []
    for seed in range(10):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in cv.split(x, y, groups):
            if min(y.iloc[test].nunique(), y.iloc[train].nunique()) < 2:
                continue
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(C=.05, max_iter=500))
            model.fit(x.iloc[train], y.iloc[train])
            pred = model.decision_function(x.iloc[test])
            scores.append(roc_auc_score(y.iloc[test], pred))
    return float(np.mean(scores))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    auc = estimate(data.filter(regex="^feature_"), data.outcome)
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
