"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Classifier of `outcome` from gene_* columns, scored by cross-validation.

IMPORTANT: rows are single cells and the file has no patient identifier. The
outcome belongs to the patient, so random splits put cells of one patient in
both train and test and reward recognising the patient. Splitting by patient is
impossible here. As a partial safeguard, whole expression clusters (found
without the outcome) are held out together. One patient can still span several
clusters, so the result is NOT a validated AUC for new patients and may well be
too high.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLUSTER_COUNTS = (8, 12, 20)  # averaged, not selected
SEEDS = (0, 1, 2)


def grouped_auc(X, y):
    """Mean pooled out-of-fold AUC with expression clusters held out whole."""
    Z = StandardScaler().fit_transform(X)
    pcs = PCA(min(15, *Z.shape), random_state=0).fit_transform(Z)
    scores = []
    for k in CLUSTER_COUNTS:
        for seed in SEEDS:
            groups = KMeans(k, n_init=10, random_state=seed).fit_predict(pcs)
            cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
            pred = np.full(len(y), np.nan)
            for train, test in cv.split(X, y, groups):
                if len(test) == 0 or len(np.unique(y[train])) < 2:
                    continue
                # scaling is fitted on the training cells only
                model = make_pipeline(StandardScaler(),
                                      LogisticRegression(C=1e-3, max_iter=1000))
                model.fit(X[train], y[train])
                pred[test] = model.decision_function(X[test])
            ok = ~np.isnan(pred)
            if len(np.unique(y[ok])) == 2:
                scores.append(roc_auc_score(y[ok], pred[ok]))
    return float(np.mean(scores))


def main():
    data = pd.read_csv(sys.argv[1])
    X = data.filter(regex=r"^gene_\d+$").fillna(0).to_numpy(float)
    y = data["outcome"].to_numpy(int)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(grouped_auc(X, y), 4)}, f)


if __name__ == "__main__":
    main()
