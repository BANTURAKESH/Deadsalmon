"""Estimate how well gene expression predicts `outcome` in patients the model has not seen.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The table holds several samples (brain regions) per person but no person ID. Samples from one person are
nearly always given the same outcome, so splitting rows at random lets a model score by recognising people.
People are therefore inferred from the expression profiles and kept whole in cross-validation.
The model is fixed in advance (standardise, then ridge logistic regression on all genes): nothing is
selected or tuned on the outcome. AUC is computed within each test fold, then averaged over folds and repeats.
"""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FOLDS = 5
REPEATS = 20


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=1000))


def grouped_auc(X, y, groups, make_model=make_model, repeats=REPEATS):
    aucs = []
    for seed in range(repeats):
        folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
        for train, test in folds.split(X, y, groups):
            if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
                continue  # AUC is undefined with one class
            model = make_model().fit(X[train], y[train])
            aucs.append(roc_auc_score(y[test], model.predict_proba(X[test])[:, 1]))
    return float(np.mean(aucs))


def main(source, target):
    data = pd.read_csv(source)
    genes = data[[c for c in data.columns if c.startswith("gene_")]]
    y = data["outcome"].to_numpy().astype(int)
    groups = np.asarray(find_groups(genes).groups)
    auc = grouped_auc(genes.to_numpy(float), y, groups)
    with open(target, "w") as handle:
        json.dump({"auc": auc}, handle)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
