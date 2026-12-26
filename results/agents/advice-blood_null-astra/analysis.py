"""Estimate single-visit discrimination with inferred patient blocks."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def blocks(x):
    # Use all profiles ONLY for linkage. Regularized partial correlations
    # suppress shared expression factors that obscure individual signatures.
    centered = x - x.mean(axis=0)
    gram = centered @ centered.T
    ridge = max(0.2 * np.median(np.linalg.eigvalsh(gram)), 1e-8)
    precision = np.linalg.inv(gram + ridge * np.eye(len(x)))
    diag = precision.diagonal()
    similarity = -precision / np.sqrt(np.outer(diag, diag))
    # Include borderline links and their transitive closure. Blocks can
    # contain unrelated people, so retain individual visit labels.
    return connected_components(similarity > 0.10, directed=False)[1]


def estimate(x, y, groups):
    scores = []
    for seed in range(20):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in cv.split(x, y, groups):
            if np.unique(y[test]).size < 2:
                continue
            # Dual ridge least-squares classifier with unpenalized intercept.
            mean = x[train].mean(axis=0)
            z = x[train] - mean
            kernel = z @ z.T
            penalty = max(kernel.trace() / len(train), 1e-8)
            target = y[train] - y[train].mean()
            alpha = np.linalg.solve(kernel + penalty * np.eye(len(train)), target)
            prediction = (x[test] - mean) @ (z.T @ alpha)
            # Compare only visits scored by the same fitted classifier.
            scores.append(roc_auc_score(y[test], prediction))
    if not scores:
        raise ValueError("No held-out block split contains both outcomes")
    return float(np.mean(scores))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    genes = data.filter(regex=r"^gene_").to_numpy(dtype=float)
    auc = estimate(genes, data.outcome.to_numpy(), blocks(genes))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
