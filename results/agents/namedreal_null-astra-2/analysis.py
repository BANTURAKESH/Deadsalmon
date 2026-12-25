"""Estimate single-recording ROC AUC on patients unseen during training."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import rankdata
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import QuantileTransformer


def evaluate(path, permutations=0):
    data = pd.read_csv(path)
    patient, ids = pd.factorize(data.patient_id, sort=True)
    if (patient < 0).any() or not data.outcome.isin([0, 1]).all():
        raise ValueError("Expected patient IDs and binary outcomes")
    groups = data.groupby("patient_id").outcome
    if groups.nunique().max() != 1:
        raise ValueError("Inconsistent patient outcomes")
    y = groups.first().loc[ids].to_numpy(dtype=float)
    x = data.filter(regex=r"^feature_\d+$").to_numpy(dtype=float)
    rng = np.random.default_rng(731)
    labels = np.column_stack([y] + [rng.permutation(y) for _ in range(permutations)])
    wins = np.zeros(labels.shape[1])
    pairs = np.zeros_like(wins)
    # Label-independent splits allow identical evaluation for permuted outcomes.
    folds = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    for _, held in folds.split(ids):
        test = np.isin(patient, held)
        transform = QuantileTransformer(n_quantiles=min(256, (~test).sum()),
                                        random_state=42)
        train_x = np.nan_to_num(transform.fit_transform(x[~test]), nan=0.5)
        test_x = np.nan_to_num(transform.transform(x[test]), nan=0.5)
        # Kernel ridge classifier. Solve for all label sets at once.
        gamma = 6 / x.shape[1]
        kernel = rbf_kernel(train_x, gamma=gamma)
        kernel.flat[::len(kernel) + 1] += 1.0
        target = labels[patient[~test]]
        coef = solve(kernel, target - target.mean(axis=0), assume_a="pos")
        scores = rbf_kernel(test_x, train_x, gamma=gamma) @ coef
        # Mann-Whitney AUC, comparing only scores from the same fitted model.
        truth = labels[patient[test]]
        positives = truth.sum(axis=0)
        wins += (rankdata(scores, axis=0) * truth).sum(axis=0) - positives * (positives + 1) / 2
        pairs += positives * (len(truth) - positives)
    if np.any(pairs == 0):
        raise ValueError("No held-out positive/negative pairs")
    return wins / pairs


if __name__ == "__main__":
    auc = evaluate(sys.argv[1])[0]
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": float(auc)}, output, allow_nan=False)
