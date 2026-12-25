"""Cross-validated AUC for outcome from gene expression, for use on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Files may contain several samples per patient without saying so. Repeat samples
are detected from their expression similarity, and each inferred patient is
kept wholly in train or wholly in test. The model is fixed in advance (no
tuning on the CV score): standardise, then L2 logistic regression. All
preprocessing is fitted inside the training folds.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS = 20
N_FOLDS = 5


def infer_patients(X, y):
    """Cluster samples whose profiles are far more alike than unrelated ones."""
    Z = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    for c in np.unique(y):  # so a real class effect is not mistaken for identity
        Z[y == c] -= Z[y == c].mean(axis=0)
    sd = Z.std(axis=0)
    C = np.corrcoef(Z[:, sd > 0] / sd[sd > 0])
    r = C[np.triu_indices_from(C, 1)]
    med = np.median(r)
    # Spread from the lower half, which repeat pairs barely affect.
    spread = med - np.quantile(r, 0.16)
    cut = med + 7 * spread
    D = np.clip(1 - C, 0, None)
    np.fill_diagonal(D, 0)
    tree = linkage(squareform(D, checks=False), "average")
    return fcluster(tree, 1 - cut, "distance")


def make_model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.01, max_iter=2000))


def cv_auc(X, y, groups, model=make_model, repeats=N_REPEATS):
    """Mean within-fold AUC over repeated patient-grouped stratified CV."""
    per_class = min(len(np.unique(groups[y == c])) for c in (0, 1))
    k = min(N_FOLDS, per_class)
    if k < 2:
        raise ValueError("Need at least two patients per outcome class")
    out = []
    for seed in range(repeats):
        folds = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
        for tr, te in folds.split(X, y, groups):
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            m = model().fit(X[tr], y[tr])
            out.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(out))


def load(path):
    df = pd.read_csv(path)
    X = df[[c for c in df.columns if c.startswith("gene_")]].to_numpy(float)
    return X, df["outcome"].to_numpy(int)


def main(src, dst):
    X, y = load(src)
    groups = infer_patients(X, y)
    print(f"{len(y)} samples, {len(np.unique(groups))} inferred patients")
    auc = cv_auc(X, y, groups)
    print(f"Patient-grouped CV AUC: {auc:.3f}")
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
