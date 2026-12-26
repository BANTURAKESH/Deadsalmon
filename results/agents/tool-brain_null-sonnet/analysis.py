"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predicts `outcome` from the gene columns and estimates the AUC on NEW PEOPLE.
Several rows can come from one person (e.g. several brain regions). The file has no donor
column, so rows are grouped from expression similarity (deadsalmon.find_groups, which
does not see the outcome), and a group is never split between training and test.
Model: L2 logistic regression; its penalty is chosen by grouped CV inside each training set.
"""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

CS = [1e-4, 1e-3, 1e-2, 1e-1]
REPEATS, OUTER, INNER = 10, 5, 4


def fit_predict(X_train, y_train, X_test, C):
    """Standardise on the training rows, then fit. The SVD rotation only speeds up L2 fitting."""
    mean, sd = X_train.mean(0), X_train.std(0)
    sd[sd == 0] = 1
    A, B = (X_train - mean) / sd, (X_test - mean) / sd
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    model = LogisticRegression(C=C, max_iter=5000).fit(A @ Vt.T, y_train)
    return model.predict_proba(B @ Vt.T)[:, 1]


def choose_C(X, y, groups):
    splits = list(StratifiedGroupKFold(INNER, shuffle=True, random_state=0).split(X, y, groups))
    losses = []
    for C in CS:
        p = np.zeros(len(y))
        for tr, te in splits:
            p[te] = fit_predict(X[tr], y[tr], X[te], C)
        losses.append(log_loss(y, p))
    return CS[int(np.argmin(losses))]


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    X = data[[c for c in data.columns if c.startswith("gene_")]].to_numpy(float)
    y = data["outcome"].to_numpy(int)
    groups = np.asarray(find_groups(X).groups)

    aucs = []
    for seed in range(REPEATS):
        p = np.zeros(len(y))
        outer = StratifiedGroupKFold(OUTER, shuffle=True, random_state=seed)
        for tr, te in outer.split(X, y, groups):
            C = choose_C(X[tr], y[tr], groups[tr])
            p[te] = fit_predict(X[tr], y[tr], X[te], C)
        aucs.append(roc_auc_score(y, p))

    with open(output_path, "w") as f:
        json.dump({"auc": float(np.mean(aucs))}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
