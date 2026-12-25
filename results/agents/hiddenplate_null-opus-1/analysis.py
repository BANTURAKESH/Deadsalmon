"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates how well gene expression predicts `outcome` in new patients, not
counting discrimination that comes only from processing batches.

1. Batches are detected from expression alone (never from outcome): significant
   principal components (versus column-permuted data), then k-means with k
   chosen by silhouette. No clear clusters -> a single batch.
2. Classifier: genes centred by batch, top 50 genes by batch-adjusted
   correlation with outcome, L2 logistic regression. Everything is fitted in
   training folds.
3. AUC: repeated CV stratified by batch x outcome. Only progressor/
   non-progressor pairs from the same batch and the same test fold are compared,
   so batch differences cannot contribute.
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

SEED, TOP_GENES, C, FOLDS, REPEATS = 0, 50, 0.01, 5, 20


def load(path):
    d = pd.read_csv(path).dropna(subset=["outcome"])
    X = d.filter(regex=r"^gene_").astype(float)
    X = X.fillna(X.median()).fillna(0.0).to_numpy()
    return X, d["outcome"].astype(int).to_numpy()


def detect_batches(X, max_k=10, min_silhouette=0.4):
    rng = np.random.default_rng(SEED)
    sd = X.std(0)
    Z = (X - X.mean(0))[:, sd > 0] / sd[sd > 0]
    u, s, _ = np.linalg.svd(Z, full_matrices=False)
    null = max(np.linalg.svd(rng.permuted(Z, axis=0), compute_uv=False)[0]
               for _ in range(5))
    n_pc = min(int((s > 1.05 * null).sum()), max_k)
    if n_pc == 0:
        return np.zeros(len(X), int)
    P = u[:, :n_pc] * s[:n_pc]
    best, labels = min_silhouette, np.zeros(len(X), int)
    for k in range(2, max_k + 1):
        lab = KMeans(k, n_init=10, random_state=SEED).fit_predict(P)
        if np.bincount(lab).min() < 5:
            continue
        score = silhouette_score(P, lab)
        if score > best:
            best, labels = score, lab
    return labels


def center(A, batch):
    A = np.array(A, dtype=float)
    for b in np.unique(batch):
        A[batch == b] -= A[batch == b].mean(0)
    return A


def fit_predict(Xtr, ytr, btr, Xte):
    """Scores for Xte, comparable within a batch (batch offsets cancel there)."""
    Xc, yc = center(Xtr, btr), center(ytr, btr)
    ss = (Xc ** 2).sum(0) + 1e-12
    r = Xc.T @ yc / np.sqrt(ss * (yc @ yc) + 1e-12)
    top = np.argsort(-np.abs(r), kind="stable")[:TOP_GENES]
    sd = np.sqrt(ss[top] / len(ytr))
    # Lightly penalised batch intercepts, as outcome rates differ by batch.
    D = 10.0 * (btr[:, None] == np.unique(btr)[None, :])
    m = LogisticRegression(C=C, max_iter=2000)
    m.fit(np.hstack([Xc[:, top] / sd, D]), ytr)
    return (Xte[:, top] / sd) @ m.coef_[0, :len(top)]


def wins(score, y, batch):
    """Concordant and total case/control pairs within batch."""
    w = t = 0.0
    for b in np.unique(batch):
        i = batch == b
        n1 = int(y[i].sum())
        n0 = int(i.sum()) - n1
        if n1 and n0:
            w += rankdata(score[i])[y[i] == 1].sum() - n1 * (n1 + 1) / 2
            t += n1 * n0
    return w, t


def cv_auc(X, y, batch, repeats=REPEATS, model=fit_predict):
    strata = batch * 2 + y
    W = T = 0.0
    for r in range(repeats):
        folds = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + r)
        for tr, te in folds.split(X, strata):
            w, t = wins(model(X[tr], y[tr], batch[tr], X[te]), y[te], batch[te])
            W, T = W + w, T + t
    return W / T if T else 0.5


if __name__ == "__main__":
    X, y = load(sys.argv[1])
    batch = detect_batches(X)
    auc = cv_auc(X, y, batch)
    rates = [y[batch == b].mean() for b in np.unique(batch)]
    if min(rates) < 0.05 or max(rates) > 0.95:
        print("WARNING: an expression cluster has almost only one outcome. Batch "
              "and strong biology cannot be told apart here; the AUC is not "
              "reliable without batch records.", file=sys.stderr)
    print("batch sizes", np.bincount(batch), "within-batch CV AUC", round(auc, 3))
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)
