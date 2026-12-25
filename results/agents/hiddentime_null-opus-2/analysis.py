"""Leakage-safe AUC estimate for `outcome` from the sensor columns.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Rows are shuffled readings of a slowly drifting pump, and the pump stays in one state for
long stretches. Random CV therefore scores near-duplicates of training rows. Instead:
  1. recover the time order from the sensors only (geodesic distances on a neighbour graph;
     the direction of time is arbitrary and irrelevant);
  2. hold out contiguous stretches, dropping training rows within a purge gap set by how
     long the sensors stay autocorrelated;
  3. fit a linear discriminant whose class shift is estimated by generalised least squares
     under the drift's autocorrelation (so slow drift is not mistaken for a state effect),
     with a Ledoit-Wolf shrunk sensor covariance;
  4. compute AUC within each held-out stretch, weighted by the number of positive/negative
     pairs and averaged over several block counts.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.stats import rankdata
from sklearn.covariance import ledoit_wolf
from sklearn.neighbors import kneighbors_graph

BLOCKS = (5, 6, 7, 8)


def time_order(X):
    for k in range(5, len(X)):
        G = kneighbors_graph(X, k, mode="distance")
        G = G.maximum(G.T)
        if connected_components(G)[0] == 1:
            break
    G.data = G.data ** 2          # favour many short hops over shortcuts
    P = shortest_path(G) ** 2     # classical MDS, first coordinate = position on the path
    B = -0.5 * (P - P.mean(0) - P.mean(1)[:, None] + P.mean())
    return np.argsort(np.linalg.eigh(B)[1][:, -1], kind="stable")


def purge_gap(X):
    """First lag at which mean sensor autocorrelation is below 0.25 (capped at n/10)."""
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
    cap = len(Z) // 10
    for lag in range(1, cap + 1):
        if np.mean(Z[lag:] * Z[:-lag]) < 0.25:
            return lag
    return cap


def drift_correlation(X):
    """Row-by-row correlation matrix: stretched-exponential fit to the sensor autocorrelation."""
    n = len(X)
    lags = np.arange(1, max(5, n // 10) + 1)
    ac = np.array([np.mean(X[k:] * X[:-k]) for k in lags])

    def f(k, a, tau, p):
        return a * np.exp(-((k / tau) ** p))

    try:
        par = curve_fit(f, lags, ac, p0=(0.8, 0.05 * n, 1.0),
                        bounds=([0.0, 0.5, 0.5], [0.99, 10.0 * n, 2.0]))[0]
    except (RuntimeError, ValueError):
        par = (0.0, 1.0, 1.0)     # fall back to independent rows
    K = f(np.abs(np.arange(n)[:, None] - np.arange(n)).astype(float), *par)
    K[np.diag_indices(n)] = 1.0
    return K


def fit_direction(X, y, K):
    A = np.c_[np.ones(len(y)), y]
    KA = np.linalg.solve(K, A)
    coef = np.linalg.solve(A.T @ KA, KA.T @ X)
    return np.linalg.solve(ledoit_wolf(X - A @ coef)[0], coef[1])


def auc(y, s):
    n1 = y.sum()
    n0 = len(y) - n1
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def blocked_auc(X, y, gap):
    """X and y must be in time order."""
    n, out = len(y), []
    K = drift_correlation(X)
    for b in BLOCKS:
        num = den = 0.0
        for te in np.array_split(np.arange(n), b):
            tr = np.r_[0:max(0, te[0] - gap), min(n, te[-1] + 1 + gap):n]
            pairs = y[te].sum() * (1 - y[te]).sum()
            if pairs == 0 or len(np.unique(y[tr])) < 2:
                continue
            w = fit_direction(X[tr], y[tr], K[np.ix_(tr, tr)])
            num += pairs * auc(y[te], X[te] @ w)
            den += pairs
        if den:
            out.append(num / den)
    if not out:
        raise ValueError("no held-out stretch contains both states; AUC cannot be estimated")
    return float(np.mean(out))


def load(path):
    d = pd.read_csv(path)
    y = d["outcome"].to_numpy(int)
    X = d[[c for c in d.columns if c.startswith("sensor_")]]
    X = X.fillna(X.median()).to_numpy(float)
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    o = time_order(X)
    return X[o], y[o]


if __name__ == "__main__":
    X, y = load(sys.argv[1])
    gap = purge_gap(X)
    a = blocked_auc(X, y, gap)
    print(f"n={len(y)} state changes={np.abs(np.diff(y)).sum()} gap={gap} auc={a:.4f}")
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": a}, f)
