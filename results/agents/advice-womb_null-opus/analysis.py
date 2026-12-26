"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predict `outcome` from gene expression; estimate AUC on NEW PATIENTS.

Rows are cells, several per patient, with no patient column. Splitting cells at random
puts cells of one patient in both training and test, and the classifier then recognises
the patient. So we infer patient-like groups and hold out whole groups:
  1. remove cell type (k-means) and sequencing depth from expression;
  2. cluster the residual profiles separately within each outcome class (a patient has
     one outcome, so no group may span both);
  3. grouped cross-validation, averaged over several clustering settings, because the
     number of patients is unknown. No setting is selected on its AUC.
The labels are used in step 2 only to forbid mixed groups. The groups are approximate.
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
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
N_TYPES, N_PCS, N_GROUPS = 6, (10, 20, 40), (5, 8, 12)  # groups are per outcome class
FOLDS, REPEATS, C = 5, 5, 1e-3


def remove_type_and_depth(X):
    # smallest non-zero value is one count: log1p(1e4 / total counts)
    low = np.array([r[r > 0].min() if (r > 0).any() else 1.0 for r in X])
    depth = np.log(1e4 / np.expm1(low))
    S = np.clip(StandardScaler().fit_transform(X), -5, 5)
    pcs = PCA(min(8, *S.shape), random_state=0).fit_transform(S)
    types = KMeans(N_TYPES, n_init=10, random_state=0).fit_predict(pcs)
    R = np.zeros_like(X)
    for t in np.unique(types):
        i = types == t
        B = np.ones((i.sum(), 1))
        if i.sum() > 10:
            B = np.c_[B, depth[i], depth[i] ** 2]
        R[i] = X[i] - B @ np.linalg.lstsq(B, X[i], rcond=None)[0]
    return R


def infer_groups(pcs, y, k):
    g = np.zeros(len(y), int)
    for v in (0, 1):
        i = y == v
        g[i] = AgglomerativeClustering(min(k, i.sum())).fit_predict(pcs[i]) + 1000 * v
    return g


def grouped_auc(X, y, g):
    # Scaling uses no labels. The rotation leaves ridge-logistic predictions
    # unchanged and only makes fitting fast.
    U, s, _ = np.linalg.svd(StandardScaler().fit_transform(X), full_matrices=False)
    F = U * s
    rng = np.random.default_rng(0)
    aucs = []
    for _ in range(REPEATS):
        fold = np.zeros(len(y), int)
        n = min(FOLDS, *(len(np.unique(g[y == v])) for v in (0, 1)))
        for v in (0, 1):
            for i, h in enumerate(rng.permutation(np.unique(g[y == v]))):
                fold[g == h] = i % n
        for f in range(n):
            te = fold == f
            m = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
            m.fit(F[~te], y[~te])
            aucs.append(roc_auc_score(y[te], m.decision_function(F[te])))
    return float(np.mean(aucs))


def estimate(X, y, verbose=False):
    R = remove_type_and_depth(X)
    R = R[:, (X > 0).mean(0) > 0.05]
    E = np.clip(StandardScaler().fit_transform(R), -4, 4)
    out = []
    for p in N_PCS:
        pcs = PCA(min(p, *E.shape), random_state=0).fit_transform(E)
        for k in N_GROUPS:
            out.append(grouped_auc(X, y, infer_groups(pcs, y, k)))
            if verbose:
                print("PCs=%d groups/class=%d: AUC %.3f" % (p, k, out[-1]))
    if verbose:
        leaky = grouped_auc(X, y, np.arange(len(y)))
        print("cells split at random (leaky, not reported): %.3f" % leaky)
    return float(np.mean(out))


def main():
    d = pd.read_csv(sys.argv[1])
    X = d[[c for c in d.columns if c.startswith("gene_")]].fillna(0).to_numpy(float)
    X = X[:, X.std(0) > 0]
    auc = estimate(X, d["outcome"].to_numpy(int), verbose=True)
    print("AUC %.3f" % auc)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
