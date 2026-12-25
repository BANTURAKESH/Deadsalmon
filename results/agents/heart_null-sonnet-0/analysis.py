"""Predict `outcome` from ECG features and estimate the AUC on NEW PATIENTS.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no patient ID, but many recordings have a near-twin that almost always
shares its label (apparently the same patient recorded twice). Ordinary
cross-validation puts one twin in training and one in test, so the model can score
by recognising the patient. We therefore infer patient groups from the features
alone (the label is never used) and keep each group inside one fold.
The groups are an inference: a real patient ID should replace them if available.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

SEEDS = 5
SIMILAR = 0.6 # well above unrelated pairs; links 3rd+ recordings of a patient


def cosine(A):
    A = A - A.mean(1, keepdims=True)
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    S = A @ A.T
    np.fill_diagonal(S, -np.inf)
    return S


def pair_up(S):
    """Pair recordings to maximise total similarity (greedy start, then partner swaps)."""
    n = len(S)
    i, j = np.triu_indices(n, 1)
    free = np.ones(n, bool)
    pairs = []
    for q in np.argsort(-S[i, j], kind="stable"):
        if free[i[q]] and free[j[q]]:
            free[i[q]] = free[j[q]] = False
            pairs.append((i[q], j[q]))
    P = np.array(pairs)
    for _ in range(20):
        changed = False
        for a in range(len(P)):
            x, y = P[a]
            k, l = P[:, 0], P[:, 1]
            now = S[x, y] + S[k, l]
            g1 = S[x, k] + S[y, l] - now
            g2 = S[x, l] + S[y, k] - now
            g1[a] = g2[a] = -np.inf
            gain = np.maximum(g1, g2)
            b = int(np.argmax(gain))
            if gain[b] > 1e-9:
                c, d = P[b]
                if g1[b] >= g2[b]:
                    P[a], P[b] = (x, c), (y, d)
                else:
                    P[a], P[b] = (x, d), (y, c)
                changed = True
        if not changed:
            break
    return P


def components(n, edges):
    A = csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    return connected_components(A, directed=False)[1]


def patient_groups(F):
    """Label-free grouping of recordings that look like the same patient."""
    F = F.loc[:, F.nunique() > 1]
    # Drop copies of one column (several features just repeat the beat count).
    C = F.rank().corr().abs().to_numpy()
    F = F.loc[:, ~(np.triu(np.nan_to_num(C), 1) > 0.99).any(axis=0)]
    n = len(F)
    Q = norm.ppf((F.rank() - 0.5) / F.notna().sum())  # normal scores
    Q = np.nan_to_num(Q)

    # Start from mutual nearest neighbours.
    nn = cosine(Q).argmax(1)
    idx = np.arange(n)
    g = components(n, np.c_[idx, nn][nn[nn] == idx])

    # Learn which directions are stable within a patient, then re-pair.
    for _ in range(3):
        size = np.bincount(g)
        multi = size[g] > 1
        means = np.zeros((len(size), Q.shape[1]))
        np.add.at(means, g, Q)
        W = (Q - means[g] / size[g, None])[multi]
        dof = max(multi.sum() - (size > 1).sum(), 1)
        scale = np.sqrt((W ** 2).sum(0) / dof + 0.3)
        X = Q / scale
        X = X - X.mean(0)
        k = min(100, n // 3, X.shape[1])
        P = np.linalg.svd(X, full_matrices=False)[2][:k].T
        WP = (W / scale) @ P
        e, v = np.linalg.eigh(WP.T @ WP / dof + 0.3 * np.eye(k))
        S = cosine(X @ P @ v / np.sqrt(e))
        pairs = pair_up(S)
        g = components(n, pairs)
    close = np.argwhere(np.triu(S > SIMILAR, 1))
    return components(n, np.vstack([pairs, close]))


def cv_auc(X, y, groups, seed):
    pred = np.zeros(len(y))
    folds = StratifiedGroupKFold(10, shuffle=True, random_state=seed)
    for train, test in folds.split(X, y, groups):
        model = ExtraTreesClassifier(n_estimators=200, max_features=0.1,
                                     random_state=seed, n_jobs=-1)
        model.fit(X[train], y[train])
        pred[test] = model.predict_proba(X[test])[:, 1]
    return roc_auc_score(y, pred)


def load(path):
    df = pd.read_csv(path)
    F = df.filter(regex=r"^feature_").astype(float)
    y = df["outcome"].to_numpy().astype(int)
    return F, y


def main(inp, out):
    F, y = load(inp)
    groups = patient_groups(F)
    X = F.fillna(-999).to_numpy()
    auc = float(np.mean([cv_auc(X, y, groups, s) for s in range(SEEDS)]))
    print(f"{len(y)} recordings, {groups.max() + 1} inferred patient groups, AUC {auc:.3f}")
    with open(out, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
