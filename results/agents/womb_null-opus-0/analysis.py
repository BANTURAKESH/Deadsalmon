"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Rows are single cells; outcome belongs to the patient, but the file has no patient ID.
Random cell-level CV therefore puts cells of one patient in train and test and is inflated.
True patient-level CV is impossible, so we hold out whole groups of similar cells instead
(clusters of expression after removing broad cell type; outcome is never used to form them).
This only partly separates patients: the AUC written is likely still optimistic
and is NOT a validated new-patient AUC.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def cv_auc(X, y, splits):
    """Within-fold AUCs, weighted by number of case/control pairs."""
    total = weight = 0.0
    for tr, te in splits:
        pairs = y[te].sum() * (1 - y[te]).sum()
        if pairs == 0 or len(np.unique(y[tr])) < 2:
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=500))
        score = model.fit(X[tr], y[tr]).decision_function(X[te])
        total += pairs * roc_auc_score(y[te], score)
        weight += pairs
    return total / weight if weight else float("nan")


def cell_groups(X):
    """Outcome-blind proxy patient groups, at several resolutions and two algorithms."""
    n = len(X)
    pcs = PCA(min(12, n - 1), random_state=0).fit_transform(StandardScaler().fit_transform(X))
    cell_type = KMeans(8, n_init=10, random_state=0).fit_predict(pcs)
    resid = X.copy()
    for c in np.unique(cell_type):
        resid[cell_type == c] -= X[cell_type == c].mean(axis=0)
    resid = StandardScaler().fit_transform(resid[:, (X > 0).mean(axis=0) > 0.05])
    Z = PCA(min(50, n - 1), random_state=0).fit_transform(resid)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    for k in (10, 15, 25):
        yield KMeans(k, n_init=5, random_state=0).fit_predict(Z)
        yield AgglomerativeClustering(k, metric="cosine", linkage="average").fit_predict(Z)


def analyse(X, y, seeds=3):
    naive = cv_auc(X, y, StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    grouped = [
        cv_auc(X, y, StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, g))
        for g in cell_groups(X) for s in range(seeds)
    ]
    return naive, np.array(grouped)


def main(src, dst):
    d = pd.read_csv(src)
    y = d["outcome"].to_numpy(int)
    X = d[[c for c in d.columns if c.startswith("gene_")]].fillna(0).to_numpy(float)
    naive, grouped = analyse(X, y)
    print(f"cell-level CV AUC (leaky, not reported): {naive:.3f}")
    print(f"held-out-group AUC: mean {np.nanmean(grouped):.3f}, "
          f"range {np.nanmin(grouped):.3f}-{np.nanmax(grouped):.3f}")
    with open(dst, "w") as f:
        json.dump({"auc": round(float(np.nanmean(grouped)), 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
