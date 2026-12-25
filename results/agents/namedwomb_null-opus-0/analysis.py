"""Patient-level estimate of how well gene expression predicts `outcome`.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The outcome belongs to the patient, so the patient (not the cell) is the unit of
analysis. Cells are averaged into one profile per patient, and a ridge classifier
is scored by leave-pair-out cross-validation: hold out one patient with and one
without the complication, fit everything on the rest, and check whether the
affected patient scores higher. The fraction ranked correctly is the AUC.
The model has no tuned settings, so there is no selection to correct for.
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd

SEED = 0
MIN_DETECTED = 0.05   # keep genes seen in at least 5% of training cells
MAX_PAIRS = 3000      # random subset of pairs if there are very many patients
N_PERM = 10000
N_BOOT = 2000


def load(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    by_patient = df.groupby("patient_id")
    if (by_patient["outcome"].nunique() != 1).any():
        raise ValueError("outcome must be constant within each patient")
    y = by_patient["outcome"].first().to_numpy(int)
    if min((y == 1).sum(), (y == 0).sum()) < 3:
        raise ValueError("need at least 3 patients per outcome")
    means = by_patient[genes].mean().to_numpy(float)
    detected = (df[genes] > 0).groupby(df["patient_id"]).mean().to_numpy(float)
    n_cells = by_patient.size().to_numpy(float)
    return means, detected, n_cells, y


def pair_weights(M, detected, n_cells, i, j):
    """w such that w @ y_centred = score(i) - score(j), trained without i and j.

    Filtering and scaling use training patients only and never use the labels.
    """
    train = np.setdiff1d(np.arange(len(M)), [i, j])
    keep = np.average(detected[train], axis=0, weights=n_cells[train]) >= MIN_DETECTED
    keep &= M[train].std(axis=0) > 0
    T = M[train][:, keep]
    mu, sd = T.mean(axis=0), T.std(axis=0)
    Z = (T - mu) / sd
    diff = (M[i, keep] - M[j, keep]) / sd
    K = Z @ Z.T
    ridge = np.trace(K) / len(train)          # fixed penalty: average kernel diagonal
    w = np.zeros(len(M))
    w[train] = np.linalg.solve(K + ridge * np.eye(len(train)), Z @ diff)
    w[train] -= w[train].mean()               # equivalent to centring training labels
    return w


def pair_wins(W, I, J, y):
    """Concordance (1, 0.5, 0) for the pairs whose two patients differ in outcome."""
    use = y[I] != y[J]
    margin = (W[use] @ y) * (y[I[use]] - y[J[use]])
    return use, np.where(np.abs(margin) < 1e-12, 0.5, margin > 0)


def main(src, dst):
    rng = np.random.default_rng(SEED)
    M, detected, n_cells, y = load(src)
    pairs = np.array(list(itertools.combinations(range(len(y)), 2)))
    if len(pairs) > MAX_PAIRS:
        pairs = pairs[rng.choice(len(pairs), MAX_PAIRS, replace=False)]
    I, J = pairs.T
    W = np.array([pair_weights(M, detected, n_cells, i, j) for i, j in pairs])

    use, wins = pair_wins(W, I, J, y)
    auc = float(wins.mean())

    # Null distribution: shuffle outcomes between patients, refit, rescore.
    null = np.array([pair_wins(W, I, J, rng.permutation(y))[1].mean()
                     for _ in range(N_PERM)])
    p = (1 + (null >= auc - 1e-12).sum()) / (N_PERM + 1)

    # Approximate interval: resample patients within each outcome group.
    boot = []
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    for _ in range(N_BOOT):
        c = np.bincount(np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))],
                        minlength=len(y))
        w = c[I[use]] * c[J[use]]
        if w.sum():
            boot.append(np.average(wins, weights=w))

    with open(dst, "w") as f:
        json.dump({"auc": auc}, f)
    print(f"patients={len(y)} ({y.sum()} affected)  AUC={auc:.3f}  "
          f"approx 95% CI={np.percentile(boot, [2.5, 97.5]).round(2)}  "
          f"permutation p={p:.3f}  null mean={null.mean():.3f} sd={null.std():.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
