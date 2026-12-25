"""Predict `outcome` (progression) from gene expression.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Processing batches are not recorded in the data, and if they are unevenly mixed
between progressors and non-progressors, ordinary cross-validation rewards the
model for recognising the batch. So:
  1. Look for batches in the expression data alone (the outcome is not used).
  2. Centre each gene within its batch.
  3. If batches are found, train on all but one and test on the one left out;
     otherwise use repeated stratified 5-fold cross-validation.
  4. Compare patients only within the same test batch (or fold) when computing AUC.
Gene selection is refitted inside every training set.
The AUC therefore describes ranking patients who were processed together.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold

SEED = 0


def load(path):
    df = pd.read_csv(path)
    genes = df.filter(regex=r"^gene_")
    genes = genes.fillna(genes.median()).fillna(0)
    return df, genes.to_numpy(float), df["outcome"].to_numpy(int)


def find_batches(X):
    """Cluster samples on unusually large principal components, if there are any."""
    n = len(X)
    sd = X.std(0)
    Z = (X[:, sd > 0] - X[:, sd > 0].mean(0)) / sd[sd > 0]
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    # Largest eigenvalue expected from pure noise (Marchenko-Pastur), with a margin.
    edge = (np.sqrt(n) + np.sqrt(Z.shape[1])) ** 2
    k = int((S[:10] ** 2 > 1.1 * edge).sum())
    best, best_score = np.zeros(n, int), 0.5  # weaker clustering than this: one batch
    if k == 0:
        return best
    P = U[:, :k] * S[:k]
    for c in range(2, min(9, n // 10 + 1)):
        labels = KMeans(c, n_init=10, random_state=SEED).fit_predict(P)
        if np.bincount(labels).min() < 8:
            continue
        score = silhouette_score(P, labels)
        if score > best_score:
            best, best_score = labels, score
    return best


def centre(X, batch):
    X = X.copy()
    for b in np.unique(batch):
        X[batch == b] -= X[batch == b].mean(0)
    return X


def fit_predict(Xtr, ytr, Xte):
    """Average of ridge logistic models on the top 20, top 100 and all genes."""
    a, b = Xtr[ytr == 1], Xtr[ytr == 0]
    t = np.abs(a.mean(0) - b.mean(0)) / np.sqrt(a.var(0) / len(a) + b.var(0) / len(b) + 1e-12)
    order = np.argsort(-t)
    pred = np.zeros(len(Xte))
    for k, C in ((20, 0.1), (100, 0.02), (Xtr.shape[1], 0.001)):
        cols = order[:k]
        model = LogisticRegression(C=C, max_iter=2000).fit(Xtr[:, cols], ytr)
        pred += model.predict_proba(Xte[:, cols])[:, 1] / 3
    return pred


def make_splits(y, batch):
    """List of repeats, each a list of (train, test) index pairs."""
    idx = np.arange(len(y))
    if len(np.unique(batch)) > 1:
        return [[(idx[batch != b], idx[batch == b]) for b in np.unique(batch)]]
    n_splits = min(5, np.bincount(y).min())
    return [list(StratifiedKFold(n_splits, shuffle=True, random_state=SEED + r).split(idx, y))
            for r in range(5)]


def evaluate(X, y, splits):
    """AUC over progressor / non-progressor pairs within the same test set."""
    wins = pairs = 0.0
    for repeat in splits:
        for tr, te in repeat:
            n1 = y[te].sum()
            n0 = len(te) - n1
            if n1 == 0 or n0 == 0 or min(y[tr].sum(), len(tr) - y[tr].sum()) < 2:
                continue
            ranks = rankdata(fit_predict(X[tr], y[tr], X[te]))
            wins += ranks[y[te] == 1].sum() - n1 * (n1 + 1) / 2
            pairs += n1 * n0
    # No usable pairs means outcome cannot be separated from batch: report chance.
    return wins / pairs if pairs else 0.5


def analyse(path):
    df, X, y = load(path)
    batch = find_batches(X)
    Xc = centre(X, batch)
    auc = evaluate(Xc, y, make_splits(y, batch))
    return auc, df, X, Xc, y, batch


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = analyse(sys.argv[1])[0]
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)


if __name__ == "__main__":
    main()
