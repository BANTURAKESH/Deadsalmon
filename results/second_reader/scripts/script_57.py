"""Estimate single-visit discrimination with likely repeat visits held together."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.model_selection import RepeatedKFold
from threadpoolctl import threadpool_limits


def visit_groups(x, cutoff=0.14):
    # IDs identify samples only. Look for unusually similar profiles after
    # accounting for shared expression patterns. Never use outcomes here.
    z = x - x.mean(axis=0)
    gram = np.cov(z)
    # Regularize on the scale of a typical eigenvalue. Remove the constant
    # direction introduced by centering across samples.
    values, vectors = np.linalg.eigh(gram)
    basis = vectors[:, 1:]
    precision = (basis / (values[1:] + np.median(values))) @ basis.T
    sd = np.sqrt(precision.diagonal())
    similarity = -precision / np.outer(sd, sd)
    return connected_components(similarity > cutoff, directed=False)[1]


def evaluate(x, y, groups):
    # Only compare scores produced by the same fitted classifier.
    folds = RepeatedKFold(n_splits=5, n_repeats=20, random_state=421)
    wins = pairs = 0
    for _, held in folds.split(np.unique(groups)):
        test = np.isin(groups, held)
        positive = y[test] == 1
        count = positive.sum()
        if count == 0 or count == len(positive):
            continue
        train = x[~test]
        mean = train.mean(axis=0)
        scale = train.std(axis=0)
        scale[scale == 0] = 1
        train = (train - mean) / scale
        # Dual ridge classifier with an unpenalized intercept (irrelevant
        # for ranking). Normalize the linear kernel by the gene count.
        kernel = train @ train.T / x.shape[1]
        labels = y[~test]
        weights = np.linalg.solve(kernel + np.eye(len(train)), labels - labels.mean())
        scores = ((x[test] - mean) / scale) @ (train.T @ weights)
        wins += rankdata(scores)[positive].sum() - count * (count + 1) / 2
        pairs += count * (len(positive) - count)
    return float(wins / pairs)


def main(source, destination):
    data = pd.read_csv(source)
    x = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    with threadpool_limits(limits=1):
        auc = evaluate(x, y, visit_groups(x))
    with open(destination, "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
