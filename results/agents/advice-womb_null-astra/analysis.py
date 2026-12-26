"""Estimate discrimination across expression groups with a neighbor buffer."""
import json
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage


def estimate(x, y, fraction=0.1):
    n = len(x)
    # Only the split design uses the full expression matrix. Remove the
    # dominant component (often sequencing depth) for matching cells.
    z = x - x.mean(axis=0)
    pc = np.linalg.eigh(z @ z.T)[1][:, -1:]
    residual = z - pc @ (pc.T @ z)
    residual /= np.maximum(np.linalg.norm(residual, axis=1, keepdims=True), 1e-12)
    groups = cut_tree(linkage(residual, method="ward"), min(20, n)).ravel()
    neighbors = np.argsort(-residual @ residual.T, axis=1)[:, :1+int(n*fraction)]
    close = np.zeros((n, n), dtype=bool)
    close[np.arange(n)[:, None], neighbors] = True
    close |= close.T.copy()
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    excluded = [close[b].any(axis=0) | (groups == i) for i, b in enumerate(blocks)]

    # Compare cells from different held-out blocks under the same fitted
    # classifier. This avoids comparing scores with different intercepts.
    gram = x @ x.T
    wins = pairs = 0
    for i, j in combinations(range(len(blocks)), 2):
        train = np.flatnonzero(~(excluded[i] | excluded[j]))
        if len(train) < max(4, n // 10) or np.unique(y[train]).size < 2:
            continue
        a, b = blocks[i], blocks[j]
        direction = y[a, None] - y[b]
        if not direction.any():
            continue
        # Dual ridge classifier with an unpenalized intercept. Center
        # using training rows alone. Common score offsets cancel in AUC.
        k = gram[np.ix_(train, train)]
        k -= k.mean(axis=0)
        k -= k.mean(axis=1, keepdims=True)
        penalty = max(np.trace(k) / len(train), 1e-8)
        alpha = np.linalg.solve(k + penalty * np.eye(len(train)),
                                y[train] - y[train].mean())
        scores = gram[:, train] @ (alpha - alpha.mean())
        margin = (scores[a, None] - scores[b]) * direction
        wins += (margin > 0).sum() + 0.5 * ((margin == 0) & (direction != 0)).sum()
        pairs += np.count_nonzero(direction)
    if not pairs:
        raise ValueError("No evaluable pairs after group and neighbor exclusions")
    return float(wins / pairs)


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1]).sort_values("sample_id")
    genes = data.filter(regex=r"^gene_").to_numpy(dtype=float)
    auc = estimate(genes, data.outcome.to_numpy(dtype=int))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
