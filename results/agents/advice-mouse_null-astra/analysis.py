"""Estimate mouse-level ROC AUC from replicate protein measurements."""
import sys
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def infer_mice(x):
    # The observed replicate structure suggests 15 measurements per mouse.
    # Use the full feature matrix only for linkage, never for model scaling.
    size = 15
    count = len(x) // size
    z = ((x - x.mean()) / x.std()).fillna(0).to_numpy()
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    # Suppress large shared shifts across replicate measurements.
    coords = u[:, 4:] * np.sqrt(s[4:])
    for _ in range(5):
        groups = cut_tree(linkage(coords, 'ward'), count).ravel()
        # Estimate within-mouse variation from intact clusters. Downweight
        # directions with high replicate variance in the next clustering.
        intact = np.bincount(groups)[groups] == size
        means = pd.DataFrame(z).groupby(groups).transform('mean').to_numpy()
        residual = (z - means)[intact]
        if not len(residual):
            break
        cov = residual.T @ residual / len(residual)
        factor = np.linalg.cholesky(cov + 0.01 * np.eye(z.shape[1]))
        coords = np.linalg.solve(factor, z.T).T

    # Start with extra clusters to isolate outliers, then allocate equal
    # numbers of slots per mouse by minimum total squared distance.
    groups = cut_tree(linkage(coords, 'ward'), round(1.25 * count)).ravel()
    seeds = np.argsort(-np.bincount(groups))[:count]
    centers = pd.DataFrame(coords).groupby(groups).mean().to_numpy()[seeds]
    for _ in range(5):
        distances = cdist(coords, centers, 'sqeuclidean')
        slots = distances.repeat(size, axis=1)
        # Allow incomplete groups if a few additional rows are present.
        if len(x) > slots.shape[1]:
            slots = np.column_stack([slots, distances])
        assignment = linear_sum_assignment(slots)[1]
        groups = np.where(assignment < count * size, assignment // size,
                          assignment - count * size)
        centers = pd.DataFrame(coords).groupby(groups).mean().to_numpy()
    return groups


def estimate(data):
    data = data.sort_values('sample_id')
    x = data.filter(regex=r'^feature_')
    groups = infer_mice(x)
    profiles = x.groupby(groups).mean()
    labels = data.outcome.groupby(groups).mean().ge(0.5).astype(int)
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)
    model = make_pipeline(SimpleImputer(strategy='mean'), StandardScaler(),
                          LogisticRegression(C=0.1))
    scores = []
    for train, test in folds.split(profiles, labels):
        model.fit(profiles.iloc[train], labels.iloc[train])
        predictions = model.decision_function(profiles.iloc[test])
        scores.append(roc_auc_score(labels.iloc[test], predictions))
    return float(np.mean(scores))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], 'w') as output:
        json.dump({'auc': auc}, output)
