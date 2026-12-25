"""Estimate the AUC for predicting `outcome` from gene expression in NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Samples from one patient are alike and share a diagnosis, so every split
(outer evaluation and inner model selection) keeps each patient on one side.
Otherwise a model can score well just by recognising patients.

The reported AUC is from nested cross-validation: the inner loop picks the model,
the outer loop scores it on patients used for neither fitting nor selection.
AUC is computed within each outer fold and then averaged, because pooling
predictions from different fitted models biases the estimate downward when
signal is weak.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUTER_SPLITS, INNER_SPLITS, REPEATS = 5, 4, 5


def candidates():
    """Regularised logistic regression: all genes, or a selected subset."""
    for k in ("all", 20, 100):
        for c in ((1e-4, 1e-3, 1e-2) if k == "all" else (1e-2, 1e-1)):
            yield make_pipeline(
                SelectKBest(k=k),
                StandardScaler(),
                LogisticRegression(C=c, max_iter=5000),
            )


def grouped_folds(y, groups, n_splits, seed):
    """Patient-grouped, stratified folds; folds lacking a class are skipped."""
    per_class = [len(np.unique(groups[y == label])) for label in (0, 1)]
    n_splits = min(n_splits, *per_class)
    if n_splits < 2:
        raise ValueError("Need at least two patients in each outcome class.")
    splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    for train, test in splitter.split(np.zeros(len(y)), y, groups):
        if len(np.unique(y[train])) == 2 and len(np.unique(y[test])) == 2:
            yield train, test


def mean_auc(model, X, y, groups, folds):
    scores = []
    for train, test in folds:
        model.fit(X[train], y[train])
        scores.append(roc_auc_score(y[test], model.decision_function(X[test])))
    return float(np.mean(scores))


def select_model(X, y, groups, seed):
    folds = list(grouped_folds(y, groups, INNER_SPLITS, seed))
    return max(candidates(), key=lambda m: mean_auc(m, X, y, groups, folds))


def main(input_path, output_path):
    data = pd.read_csv(input_path, dtype={"patient_id": str})
    genes = [c for c in data.columns if c.startswith("gene_")]
    if data["patient_id"].isna().any():
        raise ValueError("patient_id has missing values.")
    X = data[genes].to_numpy(dtype=float)
    y = data["outcome"].to_numpy(dtype=int)
    groups = data["patient_id"].to_numpy(dtype=str)
    # The data are expected to be complete; this only guards against stray gaps.
    X = np.where(np.isnan(X), 0.0, X)

    scores = []
    for seed in range(REPEATS):
        for train, test in grouped_folds(y, groups, OUTER_SPLITS, seed):
            model = select_model(X[train], y[train], groups[train], seed)
            model.fit(X[train], y[train])
            scores.append(roc_auc_score(y[test], model.decision_function(X[test])))
    auc = float(np.mean(scores))

    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"{len(y)} samples, {len(np.unique(groups))} patients, AUC = {auc:.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
