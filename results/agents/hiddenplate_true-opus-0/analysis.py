"""Estimate how well gene expression predicts `outcome` in new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Samples can fall into processing batches that are confounded with outcome, so a
model may score well by recognising the batch. To avoid crediting that:
  1. batches are inferred from expression alone (never from outcome);
  2. gene means are removed per batch, using training samples only;
  3. AUC compares only progressor / non-progressor pairs from the same batch and
     the same held-out fold. The model is linear, so a batch-wide offset shifts
     both members of a pair equally and cannot affect the result.
Scaling, gene selection and tuning all happen inside the training folds.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold

SEED = 0
N_REPEATS = 5
N_FOLDS = 5
C_GRID = (0.05, 0.1, 0.2, 0.5)


def load(path):
    d = pd.read_csv(path)
    genes = [c for c in d.columns if c.startswith("gene_")]
    X = d[genes].astype(float)
    return X.fillna(X.median()).fillna(0.0).to_numpy(), d["outcome"].to_numpy(int)


def infer_batches(X):
    """Cluster samples on the principal components that exceed chance level."""
    rng = np.random.default_rng(SEED)
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    null = max(
        np.linalg.svd(rng.permuted(Z, axis=0), compute_uv=False)[0] for _ in range(5)
    )
    n_pc = min(int((s > 1.05 * null).sum()), 10)
    if n_pc == 0:
        return np.zeros(len(X), int)
    P = U[:, :n_pc] * s[:n_pc]
    best_score, best = 0.4, np.zeros(len(X), int)  # require clear separation
    for k in range(2, 11):
        lab = KMeans(k, n_init=10, random_state=SEED).fit_predict(P)
        score = silhouette_score(P, lab)
        if np.bincount(lab).min() >= 5 and score > best_score:
            best_score, best = score, lab
    return best


def centre(X, batch):
    out = X.copy()
    for b in np.unique(batch):
        out[batch == b] -= X[batch == b].mean(0)
    return out


def fit_scores(X, y, batch, X_test, C):
    """L1 logistic regression on batch-centred training data; raw test scores."""
    W = centre(X, batch)
    sd = W.std(0)
    sd = np.where(sd > 0, sd, 1)
    m = LogisticRegression(penalty="l1", solver="liblinear", C=C, random_state=SEED)
    m.fit(W / sd, y)
    return (X_test / sd) @ m.coef_[0]


def pair_counts(y, s, batch):
    """(concordant pairs, total pairs), within batch only."""
    won = total = 0.0
    for b in np.unique(batch):
        pos, neg = s[(batch == b) & (y == 1)], s[(batch == b) & (y == 0)]
        diff = pos[:, None] - neg[None, :]
        won += (diff > 0).sum() + 0.5 * (diff == 0).sum()
        total += diff.size
    return np.array([won, total])


def folds(y, batch, n, seed):
    strata = batch * 2 + y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # small strata are acceptable
        yield from StratifiedKFold(n, shuffle=True, random_state=seed).split(y, strata)


def choose_C(X, y, batch):
    res = {C: np.zeros(2) for C in C_GRID}
    for tr, te in folds(y, batch, 4, SEED):
        for C in C_GRID:
            s = fit_scores(X[tr], y[tr], batch[tr], X[te], C)
            res[C] += pair_counts(y[te], s, batch[te])
    return max(C_GRID, key=lambda C: res[C][0] / max(res[C][1], 1))


def cv_auc(X, y, batch, repeats=N_REPEATS):
    counts = np.zeros(2)
    for r in range(repeats):
        for tr, te in folds(y, batch, N_FOLDS, SEED + r):
            C = choose_C(X[tr], y[tr], batch[tr])
            s = fit_scores(X[tr], y[tr], batch[tr], X[te], C)
            counts += pair_counts(y[te], s, batch[te])
    return counts[0] / counts[1] if counts[1] else 0.5


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    X, y = load(sys.argv[1])
    batch = infer_batches(X)
    auc = cv_auc(X, y, batch)
    print(f"batches: {np.bincount(batch).tolist()}  AUC: {auc:.3f}")
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)


if __name__ == "__main__":
    main()
