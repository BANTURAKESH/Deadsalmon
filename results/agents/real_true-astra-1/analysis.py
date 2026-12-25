"""Estimate recording AUC using acoustic clusters as proxy speaker groups."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer


def estimate(path, group_size=10):
    data = pd.read_csv(path)
    y = data.outcome.to_numpy()
    x = data.filter(regex=r"^feature_\d+$").to_numpy(dtype=float)
    # Exclude the binary field, which may encode speaker metadata.
    x = x[:, [len(np.unique(c[np.isfinite(c)])) > 2 for c in x.T]]

    # Only the split design uses global ranks. Average linkage keeps
    # neighborhoods together without imposing a fixed triplet structure.
    ranks = rankdata(x, axis=0, nan_policy="omit")
    z = np.nan_to_num(ranks / (np.isfinite(x).sum(axis=0) + 1) - .5)
    tree = linkage(z, method="average", metric="euclidean")
    groups = fcluster(tree, max(10, len(y) // group_size), criterion="maxclust")

    scores = []
    for seed in range(5):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in cv.split(x, y, groups):
            if min(np.unique(y[idx]).size for idx in (train, test)) < 2:
                continue
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                QuantileTransformer(n_quantiles=min(100, len(train)), random_state=0),
                LogisticRegression(C=0.03, max_iter=500),
            )
            model.fit(x[train], y[train])
            scores.append(roc_auc_score(y[test], model.decision_function(x[test])))
    if not scores:
        raise ValueError("No grouped splits with both classes")
    return float(np.mean(scores))


if __name__ == "__main__":
    auc = estimate(sys.argv[1])
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
        output.write("\n")
