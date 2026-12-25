"""Estimate new-patient discrimination by repeated stratified cross-validation."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold


def predict(train, labels, test):
    # Compute gene-outcome correlations using only training patients.
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    z = (train - center) / scale
    y = labels - labels.mean()
    r = (y @ z) / (len(y) * y.std())
    # Blend standardized centroid scores with a version emphasizing
    # strongly associated genes. Both weights are fixed in advance.
    weights = np.zeros_like(r)
    for vector in (r, r**3):
        weights += vector / max(np.linalg.norm(vector), 1e-12)
    return ((test - center) / scale) @ weights


def evaluate(x, y, repeats=10):
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=42)
    scores = []
    for train, test in folds.split(x, y):
        risk = predict(x[train], y[train], x[test])
        # Compare only patients scored by the same fitted model.
        scores.append(roc_auc_score(y[test], risk))
    return float(np.mean(scores))


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    data = pd.read_csv(source)
    genes = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float)
    auc = evaluate(genes, data["outcome"].to_numpy())
    with open(destination, "w") as output:
        json.dump({"auc": auc}, output)
        output.write("\n")
