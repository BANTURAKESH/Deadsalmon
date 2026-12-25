"""Gene-expression -> progression classifier, evaluated without patient leakage.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Why grouped CV: the samples are not independent. Samples from the same patient
(near-identical expression profiles, correlation ~0.4 within a cluster vs ~0
between clusters) share an outcome. Ordinary random CV lets the model recognise
a patient it has already seen, which gives AUC ~1.0 that does not transfer to
new patients. So we cluster samples into putative patients from their expression
profiles and keep every cluster inside a single CV fold.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

CLUSTER_DIST = 0.7   # correlation distance cut: samples with corr > 0.3 are grouped
N_SPLITS = 5
N_REPEATS = 20
MODEL_C = 0.01       # fixed in advance (strong L2); not tuned on the CV folds


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("input must contain an 'outcome' column")
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].astype(float)
    X = X.fillna(X.median())
    y = df["outcome"].astype(int).values
    return X.values, y


def patient_groups(X):
    """Cluster samples by expression correlation; each cluster is treated as one patient."""
    Z = StandardScaler().fit_transform(X)
    D = 1.0 - np.corrcoef(Z)
    np.fill_diagonal(D, 0.0)
    D = np.clip((D + D.T) / 2, 0, None)
    L = linkage(squareform(D, checks=False), method="average")
    return fcluster(L, t=CLUSTER_DIST, criterion="distance")


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=MODEL_C, max_iter=5000))


def grouped_cv_auc(X, y, groups):
    fold_aucs = []
    for r in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=r)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) < 2:
                continue
            m = make_model().fit(X[tr], y[tr])
            fold_aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(fold_aucs))


def naive_cv_auc(X, y):
    """Random (leaky) CV, reported for transparency only."""
    aucs = []
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=5, random_state=0)
    for tr, te in cv.split(X, y):
        m = make_model().fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs))


def main(inp, outp):
    X, y = load(inp)
    groups = patient_groups(X)
    sizes = pd.Series(groups).value_counts()
    print(f"samples={len(y)} genes={X.shape[1]} outcome_rate={y.mean():.2f}")
    print(f"putative patients (clusters)={len(sizes)} sizes={sizes.value_counts().to_dict()}")
    naive = naive_cv_auc(X, y)
    auc = grouped_cv_auc(X, y, groups)
    print(f"random-split CV AUC (leaky, not reported): {naive:.3f}")
    print(f"grouped CV AUC (reported): {auc:.3f}")
    with open(outp, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
