"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predicts `outcome` from protein levels and estimates the AUC on NEW mice.

The file holds several measurements per mouse but no mouse identifier. Splitting
rows at random puts the same mouse in training and test, so the model can score
well just by recognising the animal. We therefore
  1. reconstruct the mice from the protein values only (labels are never used),
  2. hold out whole reconstructed mice in cross-validation,
  3. drop training rows that are close neighbours of any held-out row.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MAX_PER_MOUSE = 15   # assumed largest number of measurements per mouse
PURGE_NEIGHBOURS = 5


def load(path):
    d = pd.read_csv(path)
    d = d[d.outcome.notna()].reset_index(drop=True)
    X = d[[c for c in d.columns if c.startswith("feature_")]]
    X = np.log(X.clip(lower=1e-6))
    return X.dropna(axis=1, how="all").to_numpy(), d.outcome.astype(int).to_numpy()


def capped_clusters(S, cap):
    """Greedy average-linkage clustering on similarity S, cluster size <= cap."""
    n = len(S)
    total = S.astype(float).copy()
    np.fill_diagonal(total, 0)
    link = np.where(total > 0, total, -1.0)
    size, alive, label = np.ones(n), np.ones(n, bool), np.arange(n)
    while True:
        i, j = divmod(int(link.argmax()), n)
        if link[i, j] <= 0:
            return np.unique(label, return_inverse=True)[1]
        total[i] += total[j]
        total[:, i] = total[i]
        total[i, i] = 0
        size[i] += size[j]
        alive[j] = False
        label[label == j] = i
        link[j] = link[:, j] = -1
        v = total[i] / (size * size[i])
        v[~alive | (size + size[i] > cap) | (v <= 0)] = -1
        v[i] = -1
        link[i] = link[:, i] = v


def reconstruct_mice(X):
    """Consensus of several neighbour-graph clusterings. Returns groups, neighbour order."""
    Z = (X - np.nanmean(X, 0)) / (np.nanstd(X, 0) + 1e-12)
    Z = KNNImputer(n_neighbors=5).fit_transform(Z)
    Zc = Z - np.median(Z, 1, keepdims=True)   # remove per-sample loading differences
    n = len(Z)
    together = np.zeros((n, n))
    runs = 0
    for data, metric in [(Z, "euclidean"), (Zc, "euclidean"), (Zc, "correlation")]:
        D = cdist(data, data, metric)
        np.fill_diagonal(D, np.inf)
        order = np.argsort(D, axis=1)
        for k in (5, 6, 7):
            A = np.zeros((n, n))
            A[np.arange(n)[:, None], order[:, :k]] = 1
            c = capped_clusters((A + A.T) * (1 + A @ A.T), MAX_PER_MOUSE)
            together += c[:, None] == c[None, :]
            runs += 1
    share = together / runs
    groups = capped_clusters(np.where(share >= 0.3, share, 0), MAX_PER_MOUSE)
    D = cdist(Zc, Zc)
    np.fill_diagonal(D, np.inf)
    return groups, np.argsort(D, axis=1)


def models():
    return [
        make_pipeline(SimpleImputer(), StandardScaler(), SVC(C=1.0)),
        make_pipeline(SimpleImputer(), StandardScaler(),
                      LogisticRegression(C=0.1, max_iter=5000)),
        make_pipeline(SimpleImputer(),
                      ExtraTreesClassifier(200, random_state=0, n_jobs=-1)),
    ]


def predict(model, X):
    """Probability-like score in (0, 1)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return 1 / (1 + np.exp(-2 * model.decision_function(X)))


def grouped_auc(X, y, groups, neighbours, seeds=range(5)):
    aucs = []
    for seed in seeds:
        p = np.zeros(len(y))
        splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in splitter.split(X, y, groups):
            near = np.unique(neighbours[test, :PURGE_NEIGHBOURS])
            train = np.setdiff1d(train, near)
            for m in models():
                m.fit(X[train], y[train])
                p[test] += predict(m, X[test]) / 3
        aucs.append(roc_auc_score(y, p))
    return float(np.mean(aucs))


def main(inp, out):
    X, y = load(inp)
    groups, neighbours = reconstruct_mice(X)
    auc = grouped_auc(X, y, groups, neighbours)
    sizes = np.bincount(groups)
    print(f"rows={len(y)} reconstructed mice={len(sizes)} median size={np.median(sizes):.0f} "
          f"AUC on held-out mice={auc:.3f}")
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
