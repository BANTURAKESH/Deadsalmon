#!/usr/bin/env python3
"""Predict `outcome` from gene expression; usage: python3 analysis.py INPUT.csv OUTPUT.json

Expression data often carry processing batches, and if outcome is unevenly spread over
batches a classifier can score well by recognising the batch. So this script:
 1. finds batches as well-separated sample clusters in expression space (labels unused);
 2. centres every gene within its batch;
 3. cross-validates, redoing gene selection inside each training fold;
 4. computes AUC only from progressor / non-progressor pairs in the SAME batch.
Limitation: a biological subtype forming equally sharp clusters would be treated as a batch.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold


def find_batches(X):
    """Cluster samples on leading PCs; one batch unless the separation is clear."""
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    best_score, best = 0.5, np.zeros(len(X), dtype=int)  # 0.5 = minimum silhouette
    for r in (2, 3, 5):
        P = U[:, :r] * S[:r]
        for k in range(2, min(9, len(X) // 10 + 1)):
            lab = KMeans(k, n_init=10, random_state=0).fit_predict(P)
            if np.bincount(lab).min() < 8:
                continue
            score = silhouette_score(P, lab)
            if score > best_score:
                best_score, best = score, lab
    return best


def centre_and_scale(X, batch):
    W = X.copy()
    for b in np.unique(batch):
        W[batch == b] -= X[batch == b].mean(0)
    sd = W.std(0)
    return W / np.where(sd > 0, sd, 1)


def fit_predict(Xtr, ytr, Xte):
    """Average of L2 logistic regressions on the top 20, top 100 and all genes."""
    a, b = Xtr[ytr == 1], Xtr[ytr == 0]
    t = np.abs(a.mean(0) - b.mean(0)) / np.sqrt(a.var(0) / len(a) + b.var(0) / len(b) + 1e-12)
    order = np.argsort(-t)
    pred = np.zeros(len(Xte))
    for k, C in ((20, 0.05), (100, 0.01), (Xtr.shape[1], 0.001)):
        g = order[:k]
        m = LogisticRegression(C=C, max_iter=5000).fit(Xtr[:, g], ytr)
        pred += m.predict_proba(Xte[:, g])[:, 1] / 3
    return pred


def within_batch_auc(y, score, batch):
    total = pairs = 0.0
    for b in np.unique(batch):
        m = batch == b
        n = (y[m] == 1).sum() * (y[m] == 0).sum()
        if n:
            total += n * roc_auc_score(y[m], score[m])
            pairs += n
    return total / pairs if pairs else 0.5


def main(infile, outfile):
    d = pd.read_csv(infile)
    y = d["outcome"].to_numpy().astype(int)
    X = d.filter(regex=r"^gene_").to_numpy(dtype=float)
    X = np.where(np.isnan(X), np.nan_to_num(np.nanmedian(X, axis=0)), X)

    batch = find_batches(X)
    W = centre_and_scale(X, batch)

    # Folds balanced on batch x outcome, so training folds mirror each batch's mix.
    strata = batch * 2 + y
    aucs = []
    for seed in range(20):
        score = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(W, strata):
            score[te] = fit_predict(W[tr], y[tr], W[te])
        aucs.append(within_batch_auc(y, score, batch))
    auc = float(np.mean(aucs))

    ids = np.unique(batch)
    print("batches found:", len(ids), "sizes:", np.bincount(batch).tolist())
    print("outcome rate per batch:", [round(float(y[batch == b].mean()), 2) for b in ids])
    print("within-batch cross-validated AUC:", round(auc, 3))
    with open(outfile, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
