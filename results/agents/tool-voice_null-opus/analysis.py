"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Cross-validated AUC for predicting `outcome` from voice features, for patients not seen in training.

There is no patient ID, but the recordings come in sets of (mostly) three per person. The person is therefore
inferred from the features alone (never from the outcome), and all of a person's recordings stay on the same
side of every split. Model settings are fixed in advance, and all supervised steps are fitted inside the folds.
"""
import json
import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import norm, rankdata
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVC

from deadsalmon import find_groups

SET_SIZE = 3      # recordings per person, seen as a sharp drop in similarity after the 2nd nearest neighbour
N_PCS = 60
REPEATS, FOLDS = 4, 5
CAUTION = 5.0     # recordings left without a full set join a set that is this similar (log likelihood ratio)


def same_person_llr(P, groups, shrink=0.1):
    """Log likelihood ratio, same person vs different people, for each pair of rows (two-covariance model)."""
    p = P.shape[1]
    frame = pd.DataFrame(P)
    within = (frame - frame.groupby(groups).transform("mean")).values
    many = np.bincount(groups)[groups] > 1
    S = within[many].T @ within[many] / (many.sum() - len(set(groups[many])))
    S = (1 - shrink) * S + shrink * np.eye(p) * np.trace(S) / p
    e, Q = np.linalg.eigh(S)
    T = P @ Q / np.sqrt(e)
    f, R = np.linalg.eigh(np.cov(T.T))
    T = T @ R
    between = np.maximum(f - 1, 0)
    a = 1 + between
    det = a * a - between ** 2
    q = (T * T) @ (0.5 * (1 / a - a / det))
    L = q[:, None] + q[None] + (T * (between / det)) @ T.T + (np.log(a) - 0.5 * np.log(det)).sum()
    np.fill_diagonal(L, 0)
    return (L + L.T) / 2


def merge(L, limit, threshold):
    """Average-linkage merging of the most similar sets, with at most `limit` rows in a set."""
    S = L.copy()
    np.fill_diagonal(S, -np.inf)
    size, label = np.ones(len(L)), np.arange(len(L))
    while True:
        i, j = np.unravel_index(S.argmax(), S.shape)
        if not S[i, j] > threshold:
            return np.unique(label, return_inverse=True)[1]
        row = (size[i] * S[i] + size[j] * S[j]) / (size[i] + size[j])
        S[i], S[:, i] = row, row
        S[i, i] = -np.inf
        S[j], S[:, j] = -np.inf, -np.inf
        size[i] += size[j]
        size[j] = 0
        label[label == j] = i
        full = size + size[i] > limit
        S[i, full], S[full, i] = -np.inf, -np.inf


def refine(L, g, limit):
    """Swap or move rows between sets as long as the total similarity within sets rises."""
    g, n = g.copy(), len(L)
    k, rows = g.max() + 1, np.arange(n)
    for _ in range(3000):
        G = np.zeros((n, k))
        G[rows, g] = 1
        A = L @ G
        gain = A - A[rows, g][:, None]
        swap = gain[:, g] + gain[:, g].T - 2 * L
        swap[g[:, None] == g[None]] = -np.inf
        move = np.where(G.sum(0)[None] < limit, gain, -np.inf)
        move[rows, g] = -np.inf
        s = np.unravel_index(swap.argmax(), swap.shape)
        m = np.unravel_index(move.argmax(), move.shape)
        if max(swap[s], move[m]) < 1e-6:
            break
        if swap[s] >= move[m]:
            g[s[0]], g[s[1]] = g[s[1]], g[s[0]]
        else:
            g[m[0]] = m[1]
    return np.unique(g, return_inverse=True)[1]


def infer_people(X):
    """One group per row, from the features only. Starts at deadsalmon's guess and sharpens it."""
    start = find_groups(X)
    g = np.unique(start.groups, return_inverse=True)[1]
    if not start.suspicious:
        return g
    V = X.values[:, X.nunique().values > 2]
    Z = norm.ppf((rankdata(V, axis=0) - 0.5) / len(V))
    Z = (Z - Z.mean(0)) / Z.std(0)
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    p = min(N_PCS, len(V) // 5)
    P = U[:, :p] * S[:p]
    for _ in range(8):
        L = same_person_llr(P, g)
        g = refine(L, merge(L, SET_SIZE, 0), SET_SIZE)
    L = same_person_llr(P, g)
    g = refine(L, merge(L, SET_SIZE, 0), SET_SIZE)
    # Rows left without a full set: be cautious and join them to the set of any similar row.
    for i in np.where(np.bincount(g)[g] < SET_SIZE)[0]:
        other = np.where(g == g[i], -np.inf, L[i])
        for j in np.argsort(-other)[:2]:
            if other[j] > CAUTION:
                g[g == g[i]] = g[j]
    return np.unique(g, return_inverse=True)[1]


def scores(Xtr, ytr, Xte, seed):
    """Mean of the standardised scores of an RBF SVM and gradient boosting."""
    svm = make_pipeline(
        QuantileTransformer(n_quantiles=100, output_distribution="normal", random_state=0),
        StandardScaler(), PCA(0.95, random_state=0),
        SVC(C=1.0, gamma="scale", class_weight="balanced"))
    gbm = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=8, min_child_samples=15,
                         colsample_bytree=0.1, subsample=0.7, subsample_freq=1, reg_lambda=5,
                         random_state=seed, n_jobs=2, verbose=-1)
    a = svm.fit(Xtr, ytr).decision_function(Xte)
    b = gbm.fit(Xtr, ytr).predict(Xte, raw_score=True)
    return a / (a.std() + 1e-12) + b / (b.std() + 1e-12)


def load(path):
    data = pd.read_csv(path)
    y = data["outcome"].astype(int).values
    X = data[[c for c in data.columns if c.startswith("feature_")]].astype(float)
    return X.fillna(X.median()), y


def cv_auc(X, y, groups):
    """Mean AUC per recording over the held-out folds."""
    X, aucs = X.values, []
    for seed in range(REPEATS):
        folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
        for tr, te in folds.split(X, y, groups):
            if len(set(y[te])) == 2:
                aucs.append(roc_auc_score(y[te], scores(X[tr], y[tr], X[te], seed)))
    return float(np.mean(aucs))


if __name__ == "__main__":
    X, y = load(sys.argv[1])
    auc = cv_auc(X, y, infer_people(X))
    with open(sys.argv[2], "w") as out:
        json.dump({"auc": auc}, out)
