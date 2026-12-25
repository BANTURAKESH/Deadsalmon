"""Estimate single-visit AUC with likely repeat visits held out together."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import RidgeClassifier


def visit_groups(x, threshold=0.19):
    # Partial correlations suppress broad expression patterns shared by
    # many samples. Use this unlabeled similarity only for blocking folds.
    centered = x - x.mean(axis=0)
    gram = centered @ centered.T
    scale = np.median(np.linalg.eigvalsh(gram))
    precision = np.linalg.inv(gram + 0.5 * scale * np.eye(len(x)))
    precision -= precision.mean(axis=0)
    sd = np.sqrt(precision.diagonal())
    similarity = -precision / np.outer(sd, sd)
    return connected_components(similarity > threshold, directed=False)[1]


def evaluate(x, y, groups):
    # Give each inferred patient equal total weight. Compare scores only
    # within a held-out fold so each pair uses the same fitted classifier.
    weights = 1.0 / np.bincount(groups)[groups]
    scores = []
    rng = np.random.default_rng(712)
    for _ in range(30):
        folds = rng.permutation(groups.max() + 1)[groups] % 5
        for fold in range(5):
            test = folds == fold
            train = ~test
            if np.unique(y[test]).size < 2 or np.unique(y[train]).size < 2:
                continue
            model = RidgeClassifier(alpha=0.1 * x.shape[1], solver="cholesky")
            model.fit(x[train], y[train], sample_weight=weights[train])
            pred = model.decision_function(x[test])
            scores.append(roc_auc_score(y[test], pred, sample_weight=weights[test]))
    return float(np.mean(scores))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    genes = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float)
    auc = evaluate(genes, data.outcome.to_numpy(), visit_groups(genes))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
