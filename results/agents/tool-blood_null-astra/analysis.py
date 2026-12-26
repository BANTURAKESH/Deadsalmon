import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def visit_groups(x):
    # Use all profiles only to define splits. Partial correlations add
    # links after accounting for shared expression patterns.
    guess = np.asarray(find_groups(x).groups)
    z = x - x.mean(axis=0)
    gram = z @ z.T / x.shape[1]
    ridge = 0.05 * np.median(gram.diagonal())
    precision = np.linalg.inv(gram + ridge * np.eye(len(x)))
    scale = np.sqrt(precision.diagonal())
    partial = -precision / np.outer(scale, scale)
    links = (guess[:, None] == guess) | (partial > 0.12)
    return connected_components(links, directed=False)[1]


def evaluate(x, y):
    groups = visit_groups(x)
    kernel = x @ x.T / x.shape[1]
    scores = []
    for seed in range(10):
        split = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in split.split(x, y, groups):
            if np.unique(y[test]).size < 2:
                continue
            # Linear ridge classifier in dual form with training-fold centering.
            k = kernel[np.ix_(train, train)]
            means = k.mean(axis=0)
            k = k - means - means[:, None] + means.mean()
            penalty = 0.1 * k.diagonal().mean()
            alpha = np.linalg.solve(k + penalty * np.eye(len(train)),
                                    y[train] - y[train].mean())
            # Constant offsets do not affect within-fold rankings.
            pred = (kernel[np.ix_(test, train)] - means) @ alpha
            scores.append(roc_auc_score(y[test], pred))
    return float(np.mean(scores))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    genes = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float)
    auc = evaluate(genes, data["outcome"].to_numpy())
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
