"""Estimate discrimination on new patients from mean acoustic features."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.impute import SimpleImputer


def evaluate(path, permutations=0):
    data = pd.read_csv(path, dtype={"patient_id": str})
    patients = data.groupby("patient_id")
    if patients.outcome.nunique().ne(1).any():
        raise ValueError("Expected one outcome per patient")
    x = patients[list(data.filter(regex=r"^feature_\d+$"))].mean().to_numpy()
    y = patients.outcome.first().to_numpy(dtype=float)
    rng = np.random.default_rng(731)
    labels = np.column_stack([y] + [rng.permutation(y) for _ in range(permutations)])
    scores = np.zeros_like(labels)

    # Label-independent folds allow permutations to reuse the kernel fits.
    folds = RepeatedKFold(n_splits=5, n_repeats=10, random_state=514)
    for train, test in folds.split(x):
        imputer = SimpleImputer(strategy="median")
        transform = QuantileTransformer(n_quantiles=min(100, len(train)),
                                        random_state=42)
        a = transform.fit_transform(imputer.fit_transform(x[train]))
        b = transform.transform(imputer.transform(x[test]))
        # Uniform ranks have variance 1/12, so typical similarity is near exp(-1).
        gamma = 6 / a.shape[1]
        kernel = rbf_kernel(a, gamma=gamma)
        kernel.flat[::len(train)+1] += 0.5
        # Kernel ridge classifier with an unpenalized intercept.
        weights = np.linalg.solve(kernel, rbf_kernel(a, b, gamma=gamma))
        offset = np.linalg.solve(kernel, np.ones(len(train)))
        weights += np.outer(offset / offset.sum(), 1 - weights.sum(axis=0))
        scores[test] += weights.T @ labels[train]

    # Mann-Whitney form of ROC AUC, averaging ranks for ties.
    positives = y.sum()
    ranks = rankdata(scores, axis=0)
    return ((ranks * labels).sum(axis=0) - positives * (positives + 1) / 2) / (
        positives * (len(y) - positives))


if __name__ == "__main__":
    auc = evaluate(sys.argv[1])[0]
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": float(auc)}, output, allow_nan=False)
