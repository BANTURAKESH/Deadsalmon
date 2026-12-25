"""Leakage-aware AUC estimate for predicting `outcome` from sensor columns.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The rows of the file are shuffled samples of one slowly drifting process: put in
the right order, neighbouring readings are near-copies and `outcome` comes in
long runs. Random CV (or CV by file position) then trains on near-copies of the
test rows and is wildly optimistic. So we:
  1. recover the time order from the sensors alone (spectral seriation of a
     nearest-neighbour graph; the labels are never used),
  2. cross-validate on contiguous blocks of recovered time, removing training
     rows within a gap as long as the sensor autocorrelation,
  3. compare with a null that circularly shifts the labels along time, which
     keeps the autocorrelation of both sensors and labels (printed only).
If the file is already in time order that order is used; if there is no time
structure at all, ordinary stratified CV is used.
The model (ridge logistic regression, C=0.01) is fixed, not tuned on the score.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_BLOCKS = 5
N_OFFSETS = 5
MAX_SHIFTS = 100
NULL_SECONDS = 25


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))


def standardise(X):
    sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd > 0, sd, 1)


def autocorr(Z, lag):
    return float((Z[lag:] * Z[:-lag]).mean())


def recover_order(Z):
    """Order rows along the path they trace in sensor space (labels unused)."""
    n = len(Z)
    sq = (Z ** 2).sum(1)
    D = sq[:, None] + sq[None] - 2 * Z @ Z.T
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)
    for k in range(6, n):
        S = np.zeros((n, n))
        S[np.arange(n)[:, None], nn[:, :k]] = 1
        S = np.maximum(S, S.T)
        if connected_components(S)[0] == 1:
            break
    s = 1 / np.sqrt(S.sum(1))
    _, v = np.linalg.eigh(np.eye(n) - s[:, None] * S * s)
    return np.argsort(v[:, 1] * s)


def blocked_auc(X, y, gap):
    """Pair-weighted within-block AUC, averaged over several block placements."""
    n = len(y)
    t = np.arange(n)
    size = n // N_BLOCKS
    aucs = []
    for j in range(N_OFFSETS):
        off = j * size // N_OFFSETS
        edges = [0] + list(range(off or size, n, size)) + [n]
        num = den = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            te = (t >= a) & (t < b)
            tr = (t < a - gap) | (t >= b + gap)
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            p = model().fit(X[tr], y[tr]).decision_function(X[te])
            pairs = y[te].sum() * (1 - y[te]).sum()
            num += pairs * roc_auc_score(y[te], p)
            den += pairs
        if den:
            aucs.append(num / den)
    return float(np.mean(aucs)) if aucs else 0.5


def random_auc(X, y):
    k = max(2, min(5, int(np.bincount(y, minlength=2).min())))
    aucs = []
    for seed in range(5):
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
            p = model().fit(X[tr], y[tr]).decision_function(X[te])
            aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(aucs))


def main(inp, out):
    d = pd.read_csv(inp)
    y = d["outcome"].to_numpy().astype(int)
    X = d[[c for c in d.columns if c.startswith("sensor_")]]
    X = X.fillna(X.median()).to_numpy(float)
    n = len(y)
    Z = standardise(X)

    file_ac = autocorr(Z, 1)
    order = np.arange(n)
    if file_ac < 0.5:
        rec = recover_order(Z)
        if autocorr(Z[rec], 1) >= 0.5:
            order = rec
    X, y, Z = X[order], y[order], Z[order]
    ac1 = autocorr(Z, 1)
    print(f"sensor lag-1 autocorrelation: file order {file_ac:.2f}, order used {ac1:.2f}")

    if ac1 < 0.5:
        auc = random_auc(X, y)
        print(f"no time structure found; stratified CV AUC {auc:.3f}")
    else:
        cap = n // 8
        gap = next((l for l in range(1, cap) if autocorr(Z, l) < 0.05), cap)
        print(f"outcome runs: {1 + int((np.diff(y) != 0).sum())}, purge gap: {gap} rows")
        print(f"shuffled CV AUC (leaky, for reference): {random_auc(X, y):.3f}")
        auc = blocked_auc(X, y, gap)
        print(f"blocked, purged AUC: {auc:.3f}")
        shifts = np.unique(np.linspace(gap, n - gap, MAX_SHIFTS).astype(int))
        np.random.default_rng(0).shuffle(shifts)
        t0, null = time.time(), []
        for s in shifts:
            if time.time() - t0 > NULL_SECONDS:
                break
            null.append(blocked_auc(X, np.roll(y, s), gap))
        null = np.array(null)
        p = (1 + (null >= auc).sum()) / (1 + len(null))
        print(f"label-shift null ({len(null)}): mean {null.mean():.3f}, sd {null.std():.3f}, p = {p:.3f}")

    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
