"""Gene-expression classifier for the pregnancy-complication outcome.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Input: one row per cell, columns `sample_id`, `outcome` (0/1) and `gene_*`
(log counts per 10,000). Cells carry no patient identifier, and several cells
can come from the same patient. Plain random cross-validation would then put
cells from one patient in both training and test folds and overstate how well
the model transfers to new patients.

So the score is estimated with group-held-out cross-validation: cells are
grouped by hierarchical clustering on their expression profiles (a proxy for
patient, since donor-specific expression is not otherwise available), and whole
groups are held out together. Clustering uses expression only, never outcome.
The reported AUC is the mean over several clustering resolutions and
fold shuffles.
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
N_FOLDS = 5
CLUSTER_RESOLUTIONS = (30, 50, 80)   # target number of pseudo-patient groups
N_SHUFFLES = 3                       # repeats with shuffled group-to-fold maps


def load(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    if "outcome" not in df.columns or not genes:
        raise ValueError("input needs an 'outcome' column and gene_* columns")
    X = df[genes].to_numpy(dtype=float)
    X = np.nan_to_num(X, nan=0.0)
    y = df["outcome"].to_numpy(dtype=int)
    return X, y


def make_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"),
    )


def pseudo_patient_groups(X, n_groups):
    n_groups = int(min(max(3, n_groups), max(3, X.shape[0] // 4)))
    return AgglomerativeClustering(
        n_clusters=n_groups, linkage="average", metric="correlation"
    ).fit_predict(X)


def grouped_auc(X, y, groups, rng):
    """Out-of-fold AUC with whole groups held out, averaged over shuffles."""
    aucs = []
    uniq = np.unique(groups)
    n_splits = min(N_FOLDS, len(uniq))
    for _ in range(N_SHUFFLES):
        perm = rng.permutation(len(uniq))
        relabel = dict(zip(uniq, perm))
        g = np.array([relabel[v] for v in groups])
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=n_splits).split(X, y, g):
            if len(np.unique(y[tr])) < 2:
                oof[te] = 0.5
                continue
            m = make_model().fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs)), aucs


def main(inp, outp):
    X, y = load(inp)
    rng = np.random.default_rng(SEED)
    per_res = []
    for r in CLUSTER_RESOLUTIONS:
        groups = pseudo_patient_groups(X, X.shape[0] // max(1, 400 // r))
        mean_auc, _ = grouped_auc(X, y, groups, rng)
        per_res.append(mean_auc)
        print(f"clusters~{r}: n_groups={len(np.unique(groups))} grouped AUC={mean_auc:.3f}")
    auc = float(np.mean(per_res))
    print(f"estimated AUC on new patients (grouped CV): {auc:.3f}")
    with open(outp, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
