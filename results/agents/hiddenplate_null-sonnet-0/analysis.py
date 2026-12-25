"""Predict progression from gene expression.  Usage: python3 analysis.py INPUT.csv OUTPUT.json

1. Order samples by sample_id and look for abrupt, global shifts in expression (processing
   batches). This step never looks at the outcome.
2. If batches exist, centre each gene within its batch, train on all batches but one, and
   score the held-out batch. AUC compares only patients from the same batch, so a batch with
   many progressors cannot make the classifier look good.
3. If no batches are found, use repeated stratified cross-validation.

Assumes sample_id numbers follow processing order. Batches that are mixed across IDs
would not be detected.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

MIN_BATCH = 8          # smallest run of samples treated as a batch
N_PERM = 500           # permutations for each candidate batch boundary
ALPHA = 0.01


def load(path):
    d = pd.read_csv(path)
    order = d["sample_id"].astype(str).str.extract(r"(\d+)\s*$")[0].astype(float)
    d = d.iloc[np.argsort(order.to_numpy(), kind="stable")]
    X = d[[c for c in d.columns if c.startswith("gene_")]].to_numpy(float)
    y = d["outcome"].to_numpy(int)
    X = np.where(np.isnan(X), np.nan_to_num(np.nanmedian(X, axis=0)), X)
    return X, y


def split_stats(G):
    """Between-segment sum of squares for every allowed split of an ordered Gram matrix."""
    n = len(G)
    c = G.cumsum(0).cumsum(1)
    k = np.arange(MIN_BATCH, n - MIN_BATCH + 1)
    a = c[k - 1, k - 1]                 # sum of the left/left block
    r = c[k - 1, n - 1]                 # sum of the left/all block
    t = c[n - 1, n - 1]
    left, right = a / k**2, (t - 2 * r + a) / (n - k) ** 2
    cross = (r - a) / (k * (n - k))
    return k, (left + right - 2 * cross) * k * (n - k) / n


def segment(G, start, end, rng):
    """Recursive binary segmentation; returns the batch boundaries inside [start, end)."""
    if end - start < 2 * MIN_BATCH:
        return []
    S = G[start:end, start:end]
    # re-centre within the segment
    S = S - S.mean(0) - S.mean(1)[:, None] + S.mean()
    k, s = split_stats(S)
    best = s.max()
    exceed = 0
    for _ in range(N_PERM):
        p = rng.permutation(len(S))
        exceed += split_stats(S[np.ix_(p, p)])[1].max() >= best
    if (exceed + 1) / (N_PERM + 1) > ALPHA:
        return []
    cut = start + int(k[s.argmax()])
    return segment(G, start, cut, rng) + [cut] + segment(G, cut, end, rng)


def find_batches(X):
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    cuts = segment(Z @ Z.T / Z.shape[1], 0, len(Z), np.random.default_rng(0))
    batch = np.zeros(len(X), int)
    for c in cuts:
        batch[c:] += 1
    return batch


def fit_predict(Xtr, ytr, Xte):
    """The classifier: average of a ridge logistic model on all genes and on the top 50."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    score = np.zeros(len(Xte))
    top = np.argsort(-np.abs(A.T @ (ytr - ytr.mean())))[:50]
    for cols, C in ((slice(None), 0.001), (top, 0.01)):
        m = LogisticRegression(C=C, max_iter=5000).fit(A[:, cols], ytr)
        score += m.predict_proba(B[:, cols])[:, 1]
    return score / 2


def estimate_auc(X, y, batch):
    if batch.max() == 0:
        aucs = []
        folds = min(10, np.bincount(y).min())
        for seed in range(5):
            score = np.zeros(len(y))
            for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
                score[te] = fit_predict(X[tr], y[tr], X[te])
            aucs.append(roc_auc_score(y, score))
        return float(np.mean(aucs))

    W = X.copy()
    for b in np.unique(batch):
        W[batch == b] -= X[batch == b].mean(0)
    total = pairs = 0.0
    for b in np.unique(batch):
        te, tr = batch == b, batch != b
        n1 = y[te].sum()
        weight = n1 * (te.sum() - n1)      # number of progressor/non-progressor pairs
        if weight == 0 or len(np.unique(y[tr])) < 2:
            continue
        total += weight * roc_auc_score(y[te], fit_predict(W[tr], y[tr], W[te]))
        pairs += weight
    # outcome completely confounded with batch: nothing can be learned
    return float(total / pairs) if pairs else 0.5


def main(inp, out):
    X, y = load(inp)
    batch = find_batches(X)
    for b in np.unique(batch):
        print(f"batch {b + 1}: n={np.sum(batch == b)}, progressed={y[batch == b].mean():.0%}")
    auc = estimate_auc(X, y, batch)
    print(f"estimated AUC on new patients: {auc:.3f}")
    with open(out, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
