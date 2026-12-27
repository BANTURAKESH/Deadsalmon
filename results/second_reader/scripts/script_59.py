"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` from gene expression in NEW PATIENTS.

The samples appear to include several per person (e.g. different brain regions) but
there is no donor column. Ordinary cross-validation puts one person's samples in both
training and test, so the model can score by recognising the person. We therefore infer
the groups from expression alone (the outcome is never used) and keep each group in a
single fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def infer_donors(X):
    """Label samples likely to come from the same person."""
    n = len(X)
    Xc = X - X.mean(0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(10, n // 10)  # broad shared variation hides person-specific similarity
    C = np.corrcoef(Xc - (U[:, :k] * s[:k]) @ Vt[:k])
    np.fill_diagonal(C, 0)
    # Unrelated pairs scatter about zero, so the most negative correlation
    # indicates how high a correlation can get by chance.
    threshold = 0.8 * -C.min()
    while True:
        groups = connected_components(C > threshold, directed=False)[1]
        # one person cannot plausibly supply a large share of the cohort
        if np.bincount(groups).max() <= max(3, n // 10):
            return groups
        threshold += 0.02


def main(inp, out):
    df = pd.read_csv(inp)
    X = df.filter(regex=r"^gene_").to_numpy(float)
    y = df["outcome"].to_numpy(int)
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    groups = infer_donors(X)

    # Fixed, strongly regularised model: nothing is tuned on the evaluation folds.
    model = LogisticRegression(C=0.001, max_iter=5000)
    aucs = []
    for seed in range(20):
        pred = np.zeros(len(y))
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in folds.split(X, y, groups):
            model.fit(X[train], y[train])
            pred[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))

    auc = float(np.mean(aucs))
    print(f"{len(y)} samples, {groups.max() + 1} inferred people, grouped-CV AUC {auc:.3f}")
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
