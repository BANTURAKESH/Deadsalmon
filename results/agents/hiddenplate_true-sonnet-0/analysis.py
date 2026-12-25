"""Predict progression from gene expression.  Usage: python3 analysis.py INPUT.csv OUTPUT.json

Processing batches can differ both in expression and in progression rate, which lets a model
score well by recognising the batch. To avoid that:
  * batches are detected from expression alone (no labels, no sample IDs),
  * each gene is centred within its batch (also unsupervised),
  * the AUC only compares patients from the same batch.
Gene selection and tuning happen inside the training folds (nested cross-validation).
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")


def load(path):
    df = pd.read_csv(path)
    genes = df.filter(regex=r"^gene_")
    genes = genes.fillna(genes.median()).fillna(0)
    return genes.to_numpy(float), df["outcome"].to_numpy(int)


def detect_batches(X, min_size=10, min_silhouette=0.15):
    """Ward clustering on leading PCs; a single batch unless clusters are clearly separated."""
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1)
    T = PCA(n_components=min(5, len(X) - 1), random_state=0).fit_transform(Z)
    tree = linkage(T, method="ward")
    best, best_score = np.zeros(len(X), int), min_silhouette
    for k in range(2, 9):
        labels = fcluster(tree, k, criterion="maxclust") - 1
        sizes = np.bincount(labels)
        if len(sizes) < 2 or sizes.min() < min_size:
            continue
        score = silhouette_score(T, labels)
        if score > best_score:
            best, best_score = labels, score
    return best


def centre(X, batch):
    Xc = X.copy()
    for b in np.unique(batch):
        Xc[batch == b] -= X[batch == b].mean(0)
    return Xc


def within_batch_auc(y, score, batch):
    """AUC over (progressor, non-progressor) pairs that share a batch."""
    total = pairs = 0.0
    for b in np.unique(batch):
        m = batch == b
        n = y[m].sum() * (m.sum() - y[m].sum())
        if n:
            total += n * roc_auc_score(y[m], score[m])
            pairs += n
    return total / pairs if pairs else 0.5  # outcome fully confounded with batch


def make_model(n_genes):
    pipe = Pipeline([("select", SelectKBest(f_classif)),
                     ("clf", LogisticRegression(max_iter=5000))])
    sparse = {"select__k": ["all"],
              "clf": [LogisticRegression(penalty="l1", solver="liblinear", random_state=0)],
              "clf__C": [0.1, 0.3, 1.0]}
    filtered = {"select__k": [k for k in (10, 30, 100) if k <= n_genes] or ["all"],
                "clf__C": [0.01, 0.1]}
    return GridSearchCV(pipe, [sparse, filtered], scoring="roc_auc",
                        cv=StratifiedKFold(4, shuffle=True, random_state=1))


def cross_validated_auc(X, y, batch, repeats=3):
    Xc = centre(X, batch)
    strata = batch * 2 + y
    aucs = []
    for seed in range(repeats):
        score = np.zeros(len(y))
        for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xc, strata):
            score[test] = make_model(X.shape[1]).fit(Xc[train], y[train]).predict_proba(Xc[test])[:, 1]
        aucs.append(within_batch_auc(y, score, batch))
    return float(np.mean(aucs))


def main(input_path, output_path):
    X, y = load(input_path)
    batch = detect_batches(X)
    for b in np.unique(batch):
        m = batch == b
        print(f"batch {b}: n={m.sum()}, progressed={y[m].sum()}")
    auc = cross_validated_auc(X, y, batch)
    print(f"within-batch cross-validated AUC: {auc:.3f}")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
