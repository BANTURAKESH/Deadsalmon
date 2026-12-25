"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` on NEW MICE.

The file has several measurements per mouse and no mouse identifier. Measurements from one
mouse are very similar, so splitting rows at random puts the same mouse in training and test,
and a model then scores by recognising the mouse. We therefore first reconstruct the mice from
the protein profiles (about ROWS_PER_MOUSE similar rows with the same outcome), and then
cross-validate keeping each reconstructed mouse entirely in one fold.

The reconstruction is approximate. Rows of one mouse that end up in different groups still
leak, so the estimate is more likely to be too high than too low.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROWS_PER_MOUSE = 15  # read off the nearest-neighbour structure of data.csv
SEARCH_STEPS = 700
CV_REPEATS = 3


def distances(features):
    """Euclidean distance on standardised log levels, using proteins present in both rows."""
    logged = np.log(features.clip(lower=1e-3))
    z = ((logged - logged.mean()) / logged.std().replace(0, 1)).clip(-5, 5).to_numpy()
    seen = (~np.isnan(z)).astype(float)
    a = np.nan_to_num(z)
    sq = (a ** 2) @ seen.T
    sq = sq + sq.T - 2 * a @ a.T
    d = np.sqrt(np.maximum(sq, 0) / np.maximum(seen @ seen.T, 1) * z.shape[1])
    np.fill_diagonal(d, 0)
    return (d + d.T) / 2


def swap_search(w, groups, k):
    """Swap pairs of rows between groups while total within-group similarity improves."""
    n = len(groups)
    s = np.stack([w[:, groups == g].sum(1) for g in range(k)], 1)
    for _ in range(20 * n):
        own = s[np.arange(n), groups]
        t = s[:, groups]
        gain = t + t.T - own[:, None] - own[None, :] - 2 * w
        gain[groups[:, None] == groups[None, :]] = -np.inf
        i, j = divmod(int(np.argmax(gain)), n)
        if not gain[i, j] > 1e-9:
            break
        a, b = groups[i], groups[j]
        s[:, a] += w[:, j] - w[:, i]
        s[:, b] += w[:, i] - w[:, j]
        groups[i], groups[j] = b, a
    return groups, s[np.arange(n), groups].sum()


def split_into_mice(d, w, rng):
    """Partition rows of one outcome class into equal-sized groups of similar rows."""
    n = len(d)
    k = max(1, round(n / ROWS_PER_MOUSE))
    if k == 1:
        return np.zeros(n, int)
    # start: order rows along a clustering tree and cut into equal blocks
    tree = linkage(squareform(d, checks=False), "average")
    order = np.argsort(fcluster(tree, k, "maxclust"), kind="stable")
    start = np.empty(n, int)
    start[order] = np.arange(n) * k // n
    best, value = swap_search(w, start, k)
    for _ in range(SEARCH_STEPS):
        trial = best.copy()
        a = rng.integers(k)
        link = np.bincount(best, weights=w[best == a].sum(0), minlength=k)
        link[a] = np.inf
        chosen = np.isin(trial, np.argsort(-link)[: rng.integers(2, 5)])
        trial[chosen] = rng.permutation(trial[chosen])
        trial, new_value = swap_search(w, trial, k)
        if new_value > value + 1e-9:
            best, value = trial, new_value
    return best


def reconstruct_mice(features, y):
    d = distances(features)
    off = d + np.diag(np.full(len(d), np.inf))
    scale = np.median(np.sort(off, axis=1)[:, min(3, len(d) - 2)]) or 1.0
    w = np.exp(-(d / scale) ** 2)
    np.fill_diagonal(w, 0)
    rng = np.random.default_rng(0)
    groups = np.empty(len(y), int)
    offset = 0
    for label in np.unique(y):  # a mouse has a single outcome
        idx = np.flatnonzero(y == label)
        g = split_into_mice(d[np.ix_(idx, idx)], w[np.ix_(idx, idx)], rng)
        groups[idx] = g + offset
        offset += g.max() + 1
    return groups


def models():
    """Fixed in advance; their scores are averaged, so nothing is selected on test folds."""
    def pipe(model):
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             StandardScaler(), model)
    return [pipe(LogisticRegression(C=0.01, max_iter=5000)),
            pipe(ExtraTreesClassifier(n_estimators=150, random_state=0)),
            pipe(SVC(C=1.0))]


def cross_validated_auc(x, y, groups, seed):
    folds = min(5, *(len(np.unique(groups[y == c])) for c in np.unique(y)))
    pred = np.zeros(len(y))
    cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    for train, test in cv.split(x, y, groups):
        for model in models():
            model.fit(x[train], y[train])
            if hasattr(model, "predict_proba"):
                pred[test] += model.predict_proba(x[test])[:, 1]
            else:
                pred[test] += 1 / (1 + np.exp(-model.decision_function(x[test])))
    return roc_auc_score(y, pred)


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    features = data.filter(regex=r"^feature_")
    y = data["outcome"].to_numpy()
    x = features.to_numpy(float)
    groups = reconstruct_mice(features, y)
    auc = float(np.mean([cross_validated_auc(x, y, groups, s) for s in range(CV_REPEATS)]))
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"rows={len(y)} reconstructed_mice={len(np.unique(groups))} grouped_auc={auc:.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
