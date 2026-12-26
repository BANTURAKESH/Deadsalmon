import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def donor_blocks(x):
    # Only for splitting. Downweight dominant expression axes to expose
    # additional likely repeats, then take the union of both sets of links.
    groups = find_groups(x).groups
    z = StandardScaler().fit_transform(x)
    gram = z @ z.T / z.shape[1]
    sim = np.linalg.solve(gram + 0.2 * np.eye(len(x)), gram)
    sim /= np.sqrt(np.outer(sim.diagonal(), sim.diagonal()))
    edges = np.equal.outer(groups, groups) | (sim > 0.095)
    return connected_components(edges, directed=False)[1]


def estimate(x, y):
    blocks = donor_blocks(x)
    ids = np.unique(blocks)
    rng = np.random.default_rng(827)
    scores = []
    # Compare cases and controls scored by the same fitted model.
    for _ in range(10):
        for held in np.array_split(rng.permutation(ids), 5):
            test = np.isin(blocks, held)
            if any(len(np.unique(y[m])) < 2 for m in (test, ~test)):
                continue
            scale = StandardScaler().fit(x[~test])
            model = RidgeClassifier(alpha=x.shape[1])
            model.fit(scale.transform(x[~test]), y[~test])
            pred = model.decision_function(scale.transform(x[test]))
            scores.append(roc_auc_score(y[test], pred))
    if not scores:
        raise ValueError("Insufficient independent groups for validation")
    return float(np.mean(scores))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    with threadpool_limits(limits=1):
        auc = estimate(data.filter(regex=r"^gene_\d+$").to_numpy(float),
                       data["outcome"].to_numpy())
    with open(sys.argv[2], "w") as out:
        json.dump({"auc": auc}, out, allow_nan=False)

