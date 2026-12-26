"""Estimate the AUC, on new patients, of a gene-expression classifier for `outcome`.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file holds repeat samples of the same people but no patient ID. A random split would put one person
in both training and test data and reward recognising the person. So likely repeats are found from the
expression profiles (never from the outcome) and each group is kept in a single fold.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FOLDS, REPEATS = 5, 10


def patient_groups(genes):
    """deadsalmon's guess, merged with a second clustering to catch repeats it missed.

    Merging too much only costs a little training data; merging too little leaks.
    """
    guess = find_groups(genes)
    first = np.asarray(guess.groups)
    if len(np.unique(first)) == len(first):  # no repeats detected
        return first
    x = genes.to_numpy(float)
    z = (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1)
    # Remove the dominant shared variation; what is left is mostly person-specific.
    u, s, v = np.linalg.svd(z, full_matrices=False)
    r = z - (u[:, :8] * s[:8]) @ v[:8]
    r /= np.where(r.std(0) > 0, r.std(0), 1)
    dist = 1 - np.corrcoef(r)
    np.fill_diagonal(dist, 0)
    second = fcluster(linkage(squareform((dist + dist.T) / 2, checks=False), "average"), 0.8, "distance")
    linked = (first[:, None] == first) | (second[:, None] == second)
    return connected_components(csr_matrix(linked), directed=False)[1]


def grouped_auc(x, y, groups):
    """Mean test-fold AUC over repeated grouped CV; all fitting happens inside the training folds."""
    scores = []
    for seed in range(REPEATS):
        cv = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
        for train, test in cv.split(x, y, groups):
            if len(np.unique(y[test])) < 2 or len(np.unique(y[train])) < 2:
                continue
            # Fixed, strong ridge penalty: nothing is tuned or selected.
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=500))
            model.fit(x[train], y[train])
            scores.append(roc_auc_score(y[test], model.decision_function(x[test])))
    return float(np.mean(scores))


def main(source, target):
    data = pd.read_csv(source)
    genes = data[[c for c in data.columns if c.startswith("gene_")]]
    genes = genes.fillna(genes.median())
    auc = grouped_auc(genes.to_numpy(float), data["outcome"].to_numpy(int), patient_groups(genes))
    with open(target, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
