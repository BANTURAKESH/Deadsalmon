#!/usr/bin/env python3
"""Estimate out-of-sample gene-expression AUC with repeat-profile grouping."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate(input_path):
    frame = pd.read_csv(input_path)
    if "outcome" not in frame:
        raise ValueError("input must contain an outcome column")
    genes = [c for c in frame.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("input must contain gene_* columns")
    X = frame[genes].to_numpy(dtype=float)
    y = frame["outcome"].to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must have two classes")

    # Near-identical profiles can be repeat samples even when sample IDs differ.
    # Build groups using standardized RMS profile distance; the strict cutoff
    # captures highly similar profiles while leaving ordinary nearest neighbors
    # separate. Connected components keep linked repeats in the same fold.
    spread = X.std(axis=0)
    spread[spread == 0] = 1.0
    Z = (X - X.mean(axis=0)) / spread
    distances = np.sqrt(np.mean((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2))
    np.fill_diagonal(distances, np.inf)
    adjacency = distances < 0.75
    np.fill_diagonal(adjacency, False)
    _, groups = connected_components(csr_matrix(adjacency), directed=False)

    # Repeated grouped folds reduce sensitivity to one arbitrary partition.
    predictions = np.full((10, len(y)), np.nan)
    for repeat in range(10):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True,
                                  random_state=2026 + repeat)
        for train, test in cv.split(X, y, groups):
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=10.0, max_iter=2000, solver="lbfgs"),
            )
            model.fit(X[train], y[train])
            predictions[repeat, test] = model.decision_function(X[test])
    auc = float(np.mean([roc_auc_score(y, row) for row in predictions]))
    return auc


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        json.dump({"auc": auc}, out)
        out.write("\n")


if __name__ == "__main__":
    main()
