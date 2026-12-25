#!/usr/bin/env python3
"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Does gene expression predict the patient's outcome, in patients not seen in training?

The outcome belongs to the patient, so the patient (not the cell) is the unit of
analysis: cells are averaged into one profile per patient, and all cells of a
held-out patient are held out together.

Model:      ridge classifier on all genes, standardised on training patients only,
            with one fixed penalty (no tuning, no gene selection).
Evaluation: leave-pair-out cross-validation. For each (case, control) pair, train on
            everyone else and check that the case scores higher. The AUC is the
            fraction of pairs ranked correctly. (Pooling leave-one-out scores would
            be biased downwards at this sample size.)
"""
import json
import sys

import numpy as np
import pandas as pd

SEED = 0
MAX_PAIRS = 2000       # subsample pairs in large cohorts to bound the runtime
MAX_N_PERMUTE = 60     # permutation test needs all pairs, so small cohorts only
N_PERM = 2000
N_BOOT = 2000


def load_patients(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    by_patient = df.groupby("patient_id")
    if (by_patient["outcome"].nunique() != 1).any():
        raise ValueError("outcome varies within a patient")
    X = by_patient[genes].mean().to_numpy(float)
    y = by_patient["outcome"].first().to_numpy(int)
    if min((y == 1).sum(), (y == 0).sum()) < 2:
        raise ValueError("need at least two patients per outcome class")
    return X, y


def pair_weights(X, i, j):
    """Vector w with score(i) - score(j) = w @ y for ridge trained without i and j.

    w depends only on the expression data, and is zero for the held-out patients.
    """
    train = np.ones(len(X), bool)
    train[[i, j]] = False
    mu, sd = X[train].mean(0), X[train].std(0)
    keep = sd > 1e-9
    Z = (X[train][:, keep] - mu[keep]) / sd[keep]
    K = Z @ Z.T
    penalty = np.trace(K) / len(K)
    diff = (X[i, keep] - X[j, keep]) / sd[keep]
    a = np.linalg.solve(K + penalty * np.eye(len(K)), Z @ diff)
    w = np.zeros(len(X))
    w[train] = a - a.mean()     # equivalent to centring y on the training patients
    return w


def wins(diff):
    return np.where(np.abs(diff) < 1e-12, 0.5, diff > 0).astype(float)


def main(path, out):
    rng = np.random.default_rng(SEED)
    X, y = load_patients(path)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)

    pairs = [(i, j) for i in pos for j in neg]
    if len(pairs) > MAX_PAIRS:
        pairs = [pairs[k] for k in rng.choice(len(pairs), MAX_PAIRS, replace=False)]
    win = wins(np.array([pair_weights(X, i, j) @ y for i, j in pairs]))
    auc = float(win.mean())
    with open(out, "w") as f:
        json.dump({"auc": auc}, f)
    print(f"patients: {len(pos)} with outcome, {len(neg)} without; AUC = {auc:.3f}")

    # Approximate 95% interval: resample patients, the independent units.
    pi, pj = np.array(pairs).T
    boot = []
    for _ in range(N_BOOT):
        c = np.zeros(len(y))
        for grp in (pos, neg):
            np.add.at(c, rng.choice(grp, len(grp)), 1)
        w = c[pi] * c[pj]
        if w.sum():
            boot.append((w @ win) / w.sum())
    print("approx. 95%% interval: %.2f to %.2f" % tuple(np.percentile(boot, [2.5, 97.5])))

    # Permutation test: shuffle outcomes between patients, repeat the same analysis.
    n = len(y)
    if n <= MAX_N_PERMUTE:
        a, b = np.triu_indices(n, 1)
        W = np.array([pair_weights(X, i, j) for i, j in zip(a, b)])
        null = np.empty(N_PERM)
        for k in range(N_PERM):
            yp = rng.permutation(y)
            m = yp[a] != yp[b]
            null[k] = wins((W[m] @ yp) * (yp[a[m]] - yp[b[m]])).mean()
        p = (1 + (null >= auc - 1e-12).sum()) / (N_PERM + 1)
        print(f"permutation: null mean {null.mean():.3f}, sd {null.std():.3f}, "
              f"95th percentile {np.percentile(null, 95):.3f}, one-sided p = {p:.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
