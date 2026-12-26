import json
import sys
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform


def infer_mice(x):
    # Repeated profile clusters and missingness patterns suggest 15 assays per mouse.
    # Remove common variation for matching only.
    a = np.log(x.loc[:, x.isna().mean() < .1].clip(lower=.01))
    a = (a - a.mean()).fillna(0).to_numpy()
    u, s, v = np.linalg.svd(a, full_matrices=False)
    dist = np.zeros(len(a)*(len(a)-1)//2)
    for k in [2, 4, 5]:
        residual = a - (u[:, :k]*s[:k]) @ v[:k]
        dist += pdist(residual, "cityblock") / 3
    dist += 3*pdist(x.loc[:, x.isna().mean() >= .1].isna(), "cityblock")
    dist = squareform(dist)
    groups = np.zeros(len(a), dtype=int)
    remaining = np.arange(len(a))
    count = 0
    while len(remaining) >= 15:
        tree = linkage(squareform(dist[np.ix_(remaining, remaining)]), "average")
        nodes = [[i] for i in remaining]
        before = count
        for i, j, _, size in tree:
            members = nodes[int(i)] + nodes[int(j)]
            nodes.append(members)
            if size == 15:
                count += 1
                groups[members] = count
        if before == count:
            break
        remaining = np.flatnonzero(groups == 0)
    # For incomplete panels without enough full blocks, use similarity
    # clusters at roughly the same repeat count.
    if count < 5 or len(remaining) > len(a) / 3:
        tree = linkage(squareform(dist), "average")
        return fcluster(tree, max(5, round(len(a)/15)), criterion="maxclust")
    return groups

from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def estimate(data):
    x = data.filter(regex=r"^feature_")
    y = data.outcome.to_numpy()
    groups = infer_mice(x)
    # Unresolved rows share group zero. Score pairs within each test fold
    # so both predictions come from the same fitted classifier.
    scores = []
    for seed in range(10):
        folds = GroupKFold(5, shuffle=True, random_state=seed)
        for train, test in folds.split(x, y, groups):
            if min(len(np.unique(y[idx])) for idx in (train, test)) < 2:
                continue
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(C=.01, solver="liblinear"))
            model.fit(x.iloc[train], y[train])
            scores.append(roc_auc_score(y[test], model.decision_function(x.iloc[test])))
    return float(np.mean(scores))


if __name__ == "__main__":
    auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
