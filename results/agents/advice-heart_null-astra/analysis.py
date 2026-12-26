"""Estimate recording-level ROC AUC with inferred patient groups held out."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC


def patient_groups(features):
    # Only the linkage step uses the full, unlabeled cohort. Favor detailed
    # measurements over coarse codes and downweight shared variation across leads.
    detailed = features.loc[:, features.nunique() > 30]
    if detailed.empty:
        detailed = features
    ranks = detailed.rank(pct=True).fillna(0.5)
    u, s, _ = np.linalg.svd(ranks - ranks.mean(), full_matrices=False)
    profiles = u * s / np.sqrt(s**2 + 36)
    distances = squareform(pdist(profiles, "cosine"))
    distances = np.nan_to_num(distances, nan=2.0)
    np.fill_diagonal(distances, np.inf)

    # Keep nearest neighbors together and link additional close recordings.
    # Relax the extra links if chaining creates an oversized component.
    nearest = distances.argmin(axis=1)
    for cutoff in (0.79, 0.77, 0.75, 0):
        edges = distances < cutoff
        edges[np.arange(len(features)), nearest] = True
        _, groups = connected_components(edges, directed=False)
        if np.bincount(groups).max() <= len(features) / 5:
            break
    return groups


def evaluate(x, y, groups):
    scores = []
    for seed in range(10):
        folds = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for train, test in folds.split(x, y, groups):
            if np.unique(y[test]).size < 2 or np.unique(y[train]).size < 2:
                continue
            # Learn percentiles on training ECGs only. Missing values get
            # the middle percentile. The SVM uses all available features.
            scale = QuantileTransformer(n_quantiles=min(100, len(train)),
                                        random_state=seed)
            a = np.nan_to_num(scale.fit_transform(x[train]), nan=0.5)
            b = np.nan_to_num(scale.transform(x[test]), nan=0.5)
            model = SVC(kernel="rbf", C=1).fit(a, y[train])
            scores.append(roc_auc_score(y[test], model.decision_function(b)))
    if not scores:
        raise ValueError("No grouped split had both classes in train and test")
    return float(np.mean(scores))


def main(source, output):
    data = pd.read_csv(source)
    features = data.filter(regex=r"^feature_")
    groups = patient_groups(features)
    auc = evaluate(features.to_numpy(dtype=float), data.outcome.to_numpy(), groups)
    with open(output, "w") as stream:
        json.dump({"auc": auc}, stream, allow_nan=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
