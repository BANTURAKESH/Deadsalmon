"""Predict `outcome` from protein levels and estimate the AUC on NEW mice.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

There is no mouse identifier, but rows from one mouse have very similar protein
profiles. Likely mice are therefore recovered from the features alone (never from
`outcome`) as communities of a nearest-neighbour graph, and each community is kept
entirely in training or entirely in test.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

N_NEIGHBOURS = 5
N_REPEATS = 5
N_FOLDS = 10


def load(path):
    data = pd.read_csv(path)
    X = data.filter(regex=r"^feature_").astype(float)
    y = data["outcome"].to_numpy().astype(int)
    # Protein levels are right-skewed; log them when all are non-negative.
    if np.nanmin(X.to_numpy()) >= 0:
        X = np.log(X + 1e-3)
    return X.to_numpy(), y


def neighbour_graph(X):
    """Nearest-neighbour graph, weighted up where two rows share neighbours."""
    med = np.nanmedian(X, axis=0)
    sd = np.nanstd(X, axis=0)
    Z = (X - med) / np.where(sd > 0, sd, 1)
    Z = np.clip(np.nan_to_num(Z), -5, 5)
    dist = cdist(Z, Z, "cityblock")
    np.fill_diagonal(dist, np.inf)
    n = len(Z)
    k = min(N_NEIGHBOURS, n - 1)
    A = np.zeros((n, n))
    A[np.arange(n)[:, None], np.argsort(dist, axis=1)[:, :k]] = 1
    shared = A @ A.T / k
    return (A + A.T) * (2 * shared + 0.05)


def louvain(W, seed=0):
    """Louvain modularity clustering of a symmetric weight matrix."""
    rng = np.random.default_rng(seed)
    membership = np.arange(len(W))
    while True:
        n = len(W)
        degree = W.sum(axis=1)
        total = degree.sum()
        community = np.arange(n)
        comm_degree = degree.copy()
        neighbours = [np.flatnonzero(row) for row in W]
        improved, moved = False, True
        while moved:
            moved = False
            for i in rng.permutation(n):
                old = community[i]
                comm_degree[old] -= degree[i]
                links = {old: 0.0}
                for j in neighbours[i]:
                    if j != i:
                        links[community[j]] = links.get(community[j], 0.0) + W[i, j]
                gain = {c: w - degree[i] * comm_degree[c] / total for c, w in links.items()}
                best = max(gain, key=gain.get)
                if gain[best] <= gain[old] + 1e-12:
                    best = old
                community[i] = best
                comm_degree[best] += degree[i]
                if best != old:
                    moved = improved = True
        if not improved:
            return membership
        _, community = np.unique(community, return_inverse=True)
        membership = community[membership]
        onehot = np.eye(community.max() + 1)[community]
        W = onehot.T @ W @ onehot


def cross_validated_auc(X, y, groups):
    """Repeated group-wise CV of a fixed three-model ensemble (no tuning on test folds)."""
    n_groups = [len(np.unique(groups[y == c])) for c in (0, 1)]
    n_folds = max(2, min(N_FOLDS, len(np.unique(groups)), max(n_groups)))
    aucs = []
    for seed in range(N_REPEATS):
        pred = np.full(len(y), np.nan)
        splitter = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
        for train, test in splitter.split(X, y, groups):
            models = [
                LogisticRegression(C=0.1, max_iter=5000),
                SVC(C=3, gamma="scale"),
                ExtraTreesClassifier(200, random_state=0, n_jobs=-1),
            ]
            probs = []
            for model in models:
                pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
                pipe.fit(X[train], y[train])
                if isinstance(model, SVC):
                    probs.append(expit(pipe.decision_function(X[test])))
                else:
                    probs.append(pipe.predict_proba(X[test])[:, 1])
            pred[test] = np.mean(probs, axis=0)
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs)), aucs


def main(input_path, output_path):
    X, y = load(input_path)
    groups = louvain(neighbour_graph(X))
    sizes = np.bincount(groups)
    purity = sum(max(np.sum(y[groups == g]), np.sum(1 - y[groups == g]))
                 for g in range(len(sizes))) / len(y)
    auc, aucs = cross_validated_auc(X, y, groups)
    print(f"rows={len(y)} inferred groups={len(sizes)} median size={np.median(sizes):.0f}")
    print(f"share of rows matching their group's majority outcome={purity:.3f}")
    print(f"grouped CV AUC={auc:.3f} (repeats: {', '.join(f'{a:.3f}' for a in aucs)})")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
