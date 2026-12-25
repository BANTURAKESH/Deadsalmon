"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predicts `outcome` from gene expression while guarding against batch effects.
1. Batches are detected from expression alone (no labels, no sample IDs).
2. Each gene is centred within each batch (label-free).
3. Ridge logistic regression, settings fixed in advance.
4. AUC: leave one batch out, comparing only patients within the same batch.
   With no detectable batches: repeated stratified 5-fold cross-validation.
A within-batch permutation test is printed as evidence for or against signal.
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


def detect_batches(X):
    """Cluster samples on principal components that stand out above noise."""
    n, p = X.shape
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    k_pc = int((S > 1.05 * (np.sqrt(n) + np.sqrt(p))).sum())
    none = np.zeros(n, dtype=int)
    if k_pc == 0:
        return none
    P = U[:, :k_pc] * S[:k_pc]
    best, best_score = none, 0.5  # require clearly separated clusters
    for k in range(2, min(9, n // 10 + 1)):
        lab = KMeans(k, n_init=10, random_state=0).fit_predict(P)
        if np.bincount(lab).min() < 8:
            continue
        score = silhouette_score(P, lab)
        if score > best_score:
            best, best_score = lab, score
    return best


def fit_predict(X, y, train, test):
    model = LogisticRegression(C=0.001, max_iter=5000)
    model.fit(X[train], y[train])
    return model.decision_function(X[test])


def pair_auc(y, score, weights_acc):
    """Add this group's concordant pairs and total pairs to the accumulator."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 and n0:
        r = rankdata(score)
        weights_acc[0] += r[y == 1].sum() - n1 * (n1 + 1) / 2
        weights_acc[1] += n1 * n0


def evaluate(X, y, batch, repeats):
    acc = [0.0, 0.0]
    ids = np.unique(batch)
    if len(ids) > 1:
        for b in ids:
            test, train = batch == b, batch != b
            if len(np.unique(y[train])) == 2 and len(np.unique(y[test])) == 2:
                pair_auc(y[test], fit_predict(X, y, train, test), acc)
    else:
        folds = min(5, np.bincount(y, minlength=2).min())
        if folds >= 2:
            for seed in range(repeats):
                cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
                score = np.zeros(len(y))
                for train, test in cv.split(X, y):
                    score[test] = fit_predict(X, y, train, test)
                pair_auc(y, score, acc)
    return acc[0] / acc[1] if acc[1] else 0.5


def main(inp, out):
    df = pd.read_csv(inp).dropna(subset=["outcome"])
    genes = df.filter(regex=r"^gene_")
    X = genes.fillna(genes.median()).fillna(0).to_numpy(float)
    y = df["outcome"].to_numpy().astype(int)

    batch = detect_batches(X)
    for b in np.unique(batch):
        m = batch == b
        X[m] -= X[m].mean(0)
        print(f"batch {b}: n={m.sum()}, progression rate={y[m].mean():.2f}")

    auc = evaluate(X, y, batch, repeats=10)

    rng = np.random.default_rng(0)
    null = []
    for _ in range(200):
        yp = y.copy()
        for b in np.unique(batch):
            m = batch == b
            yp[m] = rng.permutation(y[m])
        null.append(evaluate(X, yp, batch, repeats=1))
    null = np.array(null)
    p = (1 + (null >= auc).sum()) / (1 + len(null))
    print(f"AUC={auc:.3f}  permutation p={p:.3f}  null 95th pct={np.quantile(null, .95):.3f}")

    with open(out, "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
