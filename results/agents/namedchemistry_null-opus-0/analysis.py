"""Nested, person-level cross-validated AUC for predicting `outcome`.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

* The person is the unit: all samples of a person stay in the same fold, their
  processed samples are averaged, and each person is scored once.
* Imputation, scaling, estimation of technical variation (the main axes on which
  two samples of the SAME person differ), feature filtering and model choice all
  use training people only. The outer folds are never used to choose a model.
* The reported AUC is the mean over outer folds and repeats.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

OUTER, INNER, REPEATS = 5, 4, 8
NUISANCE = (1, 3)      # within-person (technical) axes projected out; never 0
LAMBDAS = (1.0, 10.0)  # ridge penalty, relative to mean kernel diagonal
TOP_K = 50             # size of the sparse candidate


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("feature_")]].fillna(0).to_numpy(float)
    pid = pd.factorize(d["person_id"])[0]
    y = d.groupby(pid)["outcome"].max().to_numpy(float)
    return X, pid, y


def aucs(S, L):
    """Column-wise AUC; NaN when a column of L has only one class."""
    r = rankdata(S, axis=0)
    n1 = L.sum(0)
    n0 = len(L) - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((r * L).sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def person_mean(F, pid, n):
    out = np.zeros((n, F.shape[1]))
    np.add.at(out, pid, F)
    return out / np.maximum(np.bincount(pid, minlength=n), 1)[:, None]


def representations(X, pid, n, train):
    """Person-level matrices, one per preprocessing choice (labels not used)."""
    rows = train[pid]
    seen = X > 0
    N = np.where(seen, X, np.nan)
    ok = seen[rows].any(0)
    med = np.zeros(X.shape[1])
    med[ok] = np.nanmedian(N[np.ix_(rows, ok)], axis=0)
    for kind in ("level", "intensity"):
        # intensity: undetected values take the training median of detected ones
        F = X if kind == "level" else np.where(seen, X - med, 0.0)
        sd = F[rows].std(0)
        sd[sd < 1e-6] = np.inf
        F = (F - F[rows].mean(0)) / sd
        D = (F - person_mean(F, pid, n)[pid])[rows]
        w, U = np.linalg.eigh(D @ D.T)
        for q in NUISANCE:
            H = F
            if q and w[-q] > 1e-6 * F.shape[1]:
                V = D.T @ U[:, -q:] / np.sqrt(w[-q:])
                H = F - (F @ V) @ V.T
            M = person_mean(H, pid, n)
            yield M - M[train].mean(0)


def ridge(K, Kx, T, lam):
    m = np.trace(K) / len(K)
    return Kx @ np.linalg.solve(K + lam * m * np.eye(len(K)), T)


def fit_score(X, pid, Y, train, test):
    """Scores on test people: array (config, person, label column)."""
    # Rows of people outside train+test are dropped before anything is estimated.
    keep = (train | test)[pid]
    X, pid = X[keep], pid[keep]
    T = Y[train] - Y[train].mean(0)
    out = []
    for M in representations(X, pid, len(train), train):
        A, B = M[train], M[test]
        K, Kx = A @ A.T, B @ A.T
        for lam in LAMBDAS:
            out.append(ridge(K, Kx, T, lam))
        sd = A.std(0)
        C = np.abs(A.T @ T) / np.maximum(sd, 1e-6)[:, None]
        S = np.empty_like(out[-1])
        for j in range(T.shape[1]):
            top = np.argpartition(-C[:, j], min(TOP_K, len(C) - 1))[:TOP_K]
            a, b = A[:, top], B[:, top]
            S[:, j] = ridge(a @ a.T, b @ a.T, T[:, j], 1.0)
        out.append(S)
    return np.array(out)


def split(people, k, rng, y=None):
    """Random folds; balanced on y when y is given."""
    f = np.empty(len(people), int)
    order = rng.permutation(len(people))
    if y is not None:
        order = order[np.argsort(y[order], kind="stable")]
    f[order] = np.arange(len(people)) % k
    return f


def nested_auc(X, pid, Y, repeats=REPEATS, seed=0, stratify=True):
    """Nested CV AUC for every label column of Y (people x columns)."""
    rng = np.random.default_rng(seed)
    n = len(Y)
    res = []
    for _ in range(repeats):
        fold = split(np.arange(n), OUTER, rng, Y[:, 0] if stratify else None)
        for k in range(OUTER):
            tr, te = fold != k, fold == k
            idx = np.flatnonzero(tr)
            inner = split(idx, INNER, rng, Y[idx, 0] if stratify else None)
            perf = []
            for j in range(INNER):
                a, b = np.zeros(n, bool), np.zeros(n, bool)
                a[idx[inner != j]] = True
                b[idx[inner == j]] = True
                perf.append([aucs(s, Y[b]) for s in fit_score(X, pid, Y, a, b)])
            perf = np.nan_to_num(np.nanmean(np.array(perf), axis=0), nan=0.5)
            best = perf.argmax(0)
            S = fit_score(X, pid, Y, tr, te)[best, :, np.arange(Y.shape[1])].T
            res.append(aucs(S, Y[te]))
    return np.nanmean(np.array(res), axis=0)


if __name__ == "__main__":
    X, pid, y = load(sys.argv[1])
    auc = float(nested_auc(X, pid, y[:, None])[0])
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
