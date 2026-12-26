"""Patient-grouped cross-validated AUC for predicting `outcome` from voice features.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file holds repeat recordings of the same people but no patient column. Splitting rows at random
puts one person's recordings in both training and test data and inflates the AUC. So we first guess, from
the features only (never the outcome), which recordings belong together, and keep them in one fold:
  1. deadsalmon.find_groups gives a first, incomplete guess.
  2. From it we learn how recordings vary within a person, and use that as a distance to match
     recordings in threes (this collection has about 3 per person). Repeated until it settles.
  3. Groups that overlap between any of the guesses are merged, so doubtful rows stay together.
The model is fixed in advance: no feature selection or tuning on the data.
"""
import itertools
import json
import os
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "2")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from lightgbm import LGBMClassifier
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import norm, rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

SPLITS = [((0,) + c, tuple(i for i in range(1, 6) if i not in c))
          for c in itertools.combinations(range(1, 6), 2)]


def distance(a):
    a = a - a.mean(1, keepdims=True)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    d = 1 - a @ a.T
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0)
    return d


def match_threes(d):
    """Partition rows into tight triplets: greedy start, then local re-splitting."""
    n = len(d)
    near = np.argsort(d + np.eye(n) * 1e3, axis=1)[:, :12]
    cand = sorted((d[i, a] + d[i, b] + d[a, b], i, a, b)
                  for i in range(n) for a, b in itertools.combinations(near[i], 2))
    free = np.ones(n, bool)
    trips = []
    for _, i, a, b in cand:
        if free[i] and free[a] and free[b]:
            trips.append([i, a, b])
            free[[i, a, b]] = False
    rest = list(np.where(free)[0])
    while len(rest) >= 3:
        i = rest.pop(0)
        rest.sort(key=lambda j: d[i, j])
        trips.append([i] + rest[:2])
        rest = rest[2:]
    label = np.full(n, -1)
    trips = np.array(trips)
    for k, t in enumerate(trips):
        label[t] = k

    def cost(t):
        return d[t[0], t[1]] + d[t[0], t[2]] + d[t[1], t[2]]

    for _ in range(20):
        changed = False
        for i in range(n):
            for j in near[i, :8]:
                p, q = label[i], label[j]
                if p == q or p < 0 or q < 0:
                    continue
                s = np.r_[trips[p], trips[q]]
                costs = [cost(s[list(u)]) + cost(s[list(v)]) for u, v in SPLITS]
                m = int(np.argmin(costs))
                if costs[m] < cost(trips[p]) + cost(trips[q]) - 1e-9:
                    u, v = SPLITS[m]
                    trips[p], trips[q] = s[list(u)], s[list(v)]
                    label[trips[p]], label[trips[q]] = p, q
                    changed = True
        if not changed:
            break
    for x, i in enumerate(np.where(label < 0)[0]):  # one or two leftovers
        label[i] = len(trips) + x
    return label


def refine(z, start, k, rounds=8):
    p = PCA(min(k, min(z.shape) - 1), random_state=0).fit_transform(z)
    k, g, d = p.shape[1], start, None
    for it in range(rounds):
        size = pd.Series(g).map(pd.Series(g).value_counts()).values
        ok = (size > 1) & (size <= 4)
        if d is not None:  # learn from the tighter groups only
            spread = np.array([d[i][g == g[i]].sum() for i in range(len(g))])
            spread = pd.Series(spread).groupby(g).transform("sum").values
            ok &= spread <= np.quantile(spread, min(0.7 + 0.03 * it, 0.95))
        if ok.sum() < 20:
            return g if d is not None else match_threes(distance(p))
        r = p[ok] - pd.DataFrame(p[ok]).groupby(g[ok]).transform("mean").values
        w = r.T @ r / ok.sum()
        w = 0.9 * w + 0.1 * np.trace(w) / k * np.eye(k)
        d = distance(p @ np.linalg.cholesky(np.linalg.inv(w)))
        g = match_threes(d)
    return g


def merge(*guesses):
    """Smallest grouping in which every guess's groups stay whole."""
    n = len(guesses[0])
    rows, cols, offset = [], [], n
    for g in guesses:
        codes = pd.factorize(g)[0]
        rows.append(np.arange(n))
        cols.append(codes + offset)
        offset += codes.max() + 1
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(offset, offset))
    return connected_components(graph, directed=False)[1][:n]


def patient_groups(X):
    values = X.loc[:, X.nunique() > 2]
    z = norm.ppf((values.rank().fillna((len(X) + 1) / 2).values - 0.5) / len(X))
    first = np.asarray(find_groups(X).groups)
    return merge(first, refine(z, first, 50), refine(z, first, 100))


def cv_auc(X, y, groups, repeats=3):
    aucs = []
    for seed in range(repeats):
        score = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
            trees = LGBMClassifier(
                n_estimators=150, learning_rate=0.05, num_leaves=15, colsample_bytree=0.2,
                subsample=0.8, subsample_freq=1, min_child_samples=10, random_state=seed,
                n_jobs=2, verbose=-1)
            linear = make_pipeline(
                QuantileTransformer(n_quantiles=100, output_distribution="normal"),
                StandardScaler(), LogisticRegression(C=0.001, max_iter=500))
            for model in (trees, linear):
                model.fit(X[tr], y[tr])
                score[te] += rankdata(model.predict_proba(X[te])[:, 1]) / len(te)
            aucs.append(roc_auc_score(y[te], score[te]))
    return float(np.mean(aucs))


def main():
    data = pd.read_csv(sys.argv[1])
    X = data[[c for c in data.columns if c.startswith("feature_")]].astype(float)
    y = data["outcome"].astype(int).values
    groups = patient_groups(X)
    auc = cv_auc(X.fillna(X.median()).values, y, groups)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main()
