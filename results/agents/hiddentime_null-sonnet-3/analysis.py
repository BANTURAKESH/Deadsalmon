"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` on NEW weeks of operation.

The file has no week/run column, and readings fall into tight clusters in sensor
space that mostly share one outcome. A random train/test split puts near-twins of
each test reading into training and grossly overstates performance. We therefore
infer operating groups from the sensors only (never the outcome) and hold out
whole groups. Groups are deliberately coarse, so that one true episode is
unlikely to be split between train and test. The reported AUC is the average
over several groupings (none is selected by its result).

The inferred groups are a proxy. If real week/run IDs exist, use them instead.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def models():
    return [
        LogisticRegression(C=0.01, max_iter=5000),
        SVC(C=1.0, gamma="scale"),
    ]


def held_out_auc(X, y, groups):
    score = np.zeros(len(y))
    folds = GroupKFold(n_splits=min(10, len(np.unique(groups))))
    for train, test in folds.split(X, y, groups):
        if len(np.unique(y[train])) < 2:
            continue
        prep = [SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()]
        A, B = X[train], X[test]
        for step in prep:
            A = step.fit_transform(A)
            B = step.transform(B)
        for m in models():
            s = m.fit(A, y[train]).decision_function(B)
            # put both models on a common scale using training scores only
            ref = m.decision_function(A)
            score[test] += (s - ref.mean()) / (ref.std() + 1e-12) / 2
    return roc_auc_score(y, score)


def main(inp, out):
    df = pd.read_csv(inp).dropna(subset=["outcome"])
    y = df["outcome"].to_numpy().astype(int)
    X = df.filter(like="sensor_").to_numpy(dtype=float)
    Z = StandardScaler().fit_transform(
        SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(X))

    aucs = []
    for dim in (10, 30):
        P = PCA(min(dim, *Z.shape), random_state=0).fit_transform(Z)
        for k in (8, 10, 12):
            for seed in (0, 1, 2):
                groups = KMeans(min(k, len(y) // 5), n_init=10, random_state=seed).fit_predict(P)
                aucs.append(held_out_auc(X, y, groups))
    auc = float(np.mean(aucs))
    print(f"group-held-out AUC: mean {auc:.3f}, range {min(aucs):.3f}-{max(aucs):.3f}")
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
