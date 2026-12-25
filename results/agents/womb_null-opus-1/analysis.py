"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Rows are CELLS but `outcome` is a property of the PATIENT, and the file has no
patient identifier. Random cell-level cross-validation puts cells of the same
patient in train and test, so a model can score well by recognising patients.
A true leave-patients-out AUC cannot be computed from these columns.

Fallback: hold out whole expression clusters (found without using outcome), so
that near-identical cells rarely straddle the split. This removes some of the
leakage, not all: a patient's cells can sit in several clusters. Read the
output as a likely optimistic stand-in, not a validated new-patient AUC.
The cell-level AUC is printed to stderr for comparison only.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLUSTER_COUNTS = (10, 20, 40)  # averaged, not selected on performance
SEEDS = (0, 1, 2)


def model():
    # All supervised fitting, including scaling, happens inside the training fold.
    return make_pipeline(StandardScaler(), LogisticRegression(C=5e-4, max_iter=2000))


def grouped_auc(X, y, groups, seed):
    """Mean within-fold AUC with no group shared between train and test."""
    aucs = []
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, groups):
        if len(set(y[tr])) == 2 and len(set(y[te])) == 2:
            score = model().fit(X[tr], y[tr]).decision_function(X[te])
            aucs.append(roc_auc_score(y[te], score))
    return float(np.mean(aucs)) if aucs else np.nan


def analyse(X, y):
    Z = StandardScaler().fit_transform(X)
    pcs = PCA(min(20, *Z.shape), random_state=0).fit_transform(Z)
    res = []
    for k in CLUSTER_COUNTS:
        g = AgglomerativeClustering(min(k, len(y) // 2)).fit_predict(pcs)
        res += [grouped_auc(X, y, g, s) for s in SEEDS]
    naive = float(np.mean([grouped_auc(X, y, np.arange(len(y)), s) for s in SEEDS]))
    auc = 0.5 if np.all(np.isnan(res)) else float(np.nanmean(res))
    return auc, naive, res


def main(inp, out):
    warnings.filterwarnings("ignore")
    d = pd.read_csv(inp)
    X = d[[c for c in d.columns if c.startswith("gene_")]].fillna(0).to_numpy(float)
    y = d["outcome"].to_numpy(int)
    auc, naive, res = analyse(X, y)
    print(f"cluster-held-out AUC {auc:.3f} (runs {np.round(res, 2).tolist()}); "
          f"leaky cell-level AUC {naive:.3f}", file=sys.stderr)
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
