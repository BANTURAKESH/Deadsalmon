"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Each row is a cell, but outcome belongs to the patient, and there is no patient column.
Random cross-validation puts cells from one patient in both training and test sets, so the
model can score by recognising the patient. Instead, similar cells are clustered (without
using outcome) and each cluster is held out whole.

The clusters are only a stand-in for patients. Treat the result as a rough estimate, not as
a validated new-patient AUC.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

# Fixed in advance of scoring; the estimate is averaged over them rather than picking one.
N_PCS = (10, 25)
N_CLUSTERS = (10, 20, 30, 40)
SEEDS = (0, 1, 2)


def cv_auc(X, y, splits):
    pred = np.zeros(len(y))
    for train, test in splits:
        model = LogisticRegression(C=0.003, max_iter=5000).fit(X[train], y[train])
        pred[test] = model.predict_proba(X[test])[:, 1]
    return roc_auc_score(y, pred)


def main(in_path, out_path):
    data = pd.read_csv(in_path)
    X = data.filter(regex=r"^gene_").fillna(0).to_numpy(float)
    y = data["outcome"].to_numpy(int)

    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    pcs = PCA(min(max(N_PCS), len(y) - 1), svd_solver="full").fit_transform(Z)

    results = []
    for k in N_PCS:
        P = pcs[:, :k] / (np.linalg.norm(pcs[:, :k], axis=1, keepdims=True) + 1e-12)
        for n in N_CLUSTERS:
            groups = AgglomerativeClustering(
                min(n, len(y)), metric="cosine", linkage="average").fit_predict(P)
            for seed in SEEDS:
                folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
                results.append(cv_auc(X, y, folds.split(X, y, groups)))

    naive = cv_auc(X, y, StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    auc = float(np.mean(results))
    print(f"random-cell CV AUC (leaks patient identity): {naive:.3f}")
    print(f"cluster-held-out AUC: mean {auc:.3f}, range {min(results):.3f}-{max(results):.3f}")
    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 3)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
