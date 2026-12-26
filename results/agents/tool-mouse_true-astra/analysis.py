"""Single-measurement AUC with inferred mice held out."""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.sparse.csgraph import connected_components
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def infer_blocks(x):
    # Unlabeled profiles are used globally only to set fold boundaries.
    initial = np.asarray(find_groups(x.to_numpy()).groups)
    t = np.log(x.where(x > 0))
    z = ((t - t.mean()) / t.std()).fillna(0)
    # Downweight directions that vary strongly among likely repeats.
    residual = z - z.groupby(initial).transform("mean")
    variance, axes = np.linalg.eigh(residual.T @ residual / len(x))
    profiles = (z.to_numpy() @ axes) / np.sqrt(variance + 0.015)
    # Typical replicate count inferred from cluster sizes in data.csv.
    count = max(2, round(len(x) / 15))
    clusters = cut_tree(linkage(profiles, "ward"), n_clusters=count).ravel()
    incomplete = np.bincount(clusters)[clusters] % 15 != 0
    if incomplete.mean() < 0.4:
        clusters[incomplete] = count
    # Keep links from either clustering together, including transitive links.
    links = (initial[:, None] == initial) | (clusters[:, None] == clusters)
    return connected_components(links, directed=False)[1]


def estimate(x, y):
    groups = infer_blocks(x)
    scores = []
    for seed in range(10):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for train, test in cv.split(x, y, groups):
            if min(np.unique(y[idx]).size for idx in (train, test)) < 2:
                continue
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(C=0.1, solver="liblinear", random_state=0))
            model.fit(x.iloc[train], y[train])
            scores.append(roc_auc_score(y[test], model.decision_function(x.iloc[test])))
    if not scores:
        raise ValueError("No grouped folds with both classes")
    return float(np.mean(scores))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    auc = estimate(data.filter(regex=r"^feature_"), data.outcome.to_numpy())
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
