"""Estimate discrimination on unseen donors from gene expression."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def infer_groups(x, cutoff=0.065):
    # For linkage only, damp dominant expression patterns shared across
    # many samples. The ridge term limits amplification of noisy directions.
    z = StandardScaler().fit_transform(x)
    gram = z @ z.T / x.shape[1]
    h = np.linalg.solve(gram + 0.1 * np.eye(len(x)), gram)
    norm = np.sqrt(h.diagonal().clip(min=1e-12))
    similarity = h / np.outer(norm, norm)
    # Above most third-nearest similarities on the original cohort.
    # Keep transitive links even if they merge multiple likely donors.
    return connected_components(similarity >= cutoff, directed=False)[1]


def evaluate(x, y, groups):
    scores = []
    for seed in range(20):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in cv.split(x, y, groups):
            if min(np.unique(y[idx]).size for idx in (train, test)) < 2:
                continue
            model = make_pipeline(StandardScaler(),
                                  RidgeClassifier(alpha=x.shape[1]))
            model.fit(x[train], y[train])
            pred = model.decision_function(x[test])
            # Compare predictions from the same fitted model only.
            scores.append(roc_auc_score(y[test], pred))
    if not scores:
        raise ValueError("Insufficient independent groups for validation")
    return float(np.mean(scores))


def main(source, destination):
    frame = pd.read_csv(source)
    x = frame.filter(regex=r"^gene_[0-9]+$").to_numpy(dtype=float)
    y = frame["outcome"].to_numpy()
    with threadpool_limits(limits=1):
        auc = evaluate(x, y, infer_groups(x))
    with open(destination, "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
