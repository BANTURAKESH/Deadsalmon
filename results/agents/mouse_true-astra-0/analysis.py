"""Estimate mouse-level AUC assuming 15 replicate measurements per mouse."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster, to_tree
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def infer_groups(features):
    # Used only to construct validation units. No outcome or ID information.
    n, p = features.shape
    size = 15
    count = round(n / size)
    a = np.log(features) if features.min().min() > 0 else features
    z = ((a - a.mean()) / a.std()).fillna(0).to_numpy()
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    coords = u * np.sqrt(s)
    # Downweight directions that vary substantially within likely replicates.
    for step in range(3):
        tree = linkage(coords, method="ward")
        labels = fcluster(tree, count, criterion="maxclust")
        selected = np.bincount(labels)[labels] == size
        if step == 2 or selected.sum() < p:
            break
        centers = pd.DataFrame(z).groupby(labels).transform("mean").to_numpy()
        diff = (z - centers)[selected]
        cov = diff.T @ diff / len(diff) + 0.015 * np.eye(p)
        coords = np.linalg.solve(np.linalg.cholesky(cov), z.T).T

    def cut(node):
        if node.count <= size:
            return [node.pre_order()]
        return cut(node.left) + cut(node.right)

    parts = cut(to_tree(tree))
    groups = [part for part in parts if len(part) == size]
    small = [part for part in parts if len(part) < size]
    # Join closest complementary fragments first.
    while len(small) > 1:
        means = np.array([coords[part].mean(axis=0) for part in small])
        distances = cdist(means, means)
        lengths = np.array(list(map(len, small)))
        total = lengths[:, None] + lengths
        valid = np.triu(total <= size, 1)
        if not valid.any():
            break
        if (total[valid] == size).any():
            valid &= total == size
        distances[~valid] = np.inf
        i, j = np.unravel_index(distances.argmin(), distances.shape)
        merged = small.pop(j) + small.pop(i)
        (groups if len(merged) == size else small).append(merged)
    ids = np.empty(n, dtype=int)
    for i, part in enumerate(groups + small):
        ids[part] = i
    return ids


def evaluate(x, y, groups, repeats=10):
    # Keep conflicting labels in the same fold, without majority relabeling.
    from sklearn.model_selection import StratifiedGroupKFold
    if len(np.unique(groups)) == len(y):
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=42)
        splits = cv.split(x, y)
    else:
        splits = (pair for seed in range(repeats) for pair in
                  StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(x, y, groups))
    scores = []
    for train, test in splits:
        if np.unique(y[test]).size < 2:
            continue
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=0.1, max_iter=500))
        model.fit(x[train], y[train])
        scores.append(roc_auc_score(y[test], model.decision_function(x[test])))
    return float(np.mean(scores))


def prepare(data):
    features = data.filter(regex=r"^feature_")
    groups = infer_groups(features)
    outcomes = data["outcome"].groupby(groups)
    if outcomes.nunique().max() > 1:
        # Mouse assignments are uncertain. Keep entire clusters together
        # and score individual measurements without using labels to pool rows.
        return features.to_numpy(), data["outcome"].to_numpy(), groups
    profiles = features.groupby(groups).median()
    return profiles.to_numpy(), outcomes.first().to_numpy(), profiles.index.to_numpy()


if __name__ == "__main__":
    auc = evaluate(*prepare(pd.read_csv(sys.argv[1])))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
        output.write("\n")
