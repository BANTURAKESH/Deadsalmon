"""Estimate mouse-level ROC AUC from repeated held-out comparisons."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler


def evaluate(data):
    proteins = data.filter(regex=r"^feature_[0-9]+$").columns
    mice = data.groupby("mouse_id")
    if not mice.outcome.nunique().eq(1).all():
        raise ValueError("Expected one outcome per mouse")
    x = mice[proteins].mean().to_numpy()
    y = mice.outcome.first().to_numpy(dtype=float)

    # Label-independent splits let us reuse the same ridge regression
    # operator for the original labels and every mouse-level permutation.
    rng = np.random.default_rng(42)
    labels = np.column_stack([y] + [rng.permutation(y) for _ in range(999)])
    wins = np.zeros(labels.shape[1])
    pairs = np.zeros_like(wins)
    cv = RepeatedKFold(n_splits=5, n_repeats=20, random_state=17)
    for train, test in cv.split(x):
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        a = scaler.fit_transform(imputer.fit_transform(x[train]))
        b = scaler.transform(imputer.transform(x[test]))
        # Dual ridge classifier with alpha=10. With centered training
        # features, the intercept cancels in within-fold comparisons.
        kernel = a @ a.T + 10 * np.eye(len(train))
        weights = np.linalg.solve(kernel, a @ b.T).T
        scores = weights @ labels[train]

        # Compare only mice scored by the same fitted classifier.
        i, j = np.triu_indices(len(test), 1)
        diff = labels[test[i]] - labels[test[j]]
        margin = diff * (scores[i] - scores[j])
        wins += ((margin > 0) + 0.5 * ((margin == 0) & (diff != 0))).sum(axis=0)
        pairs += (diff != 0).sum(axis=0)
    auc = wins / pairs
    return float(auc[0]), float(np.mean(auc >= auc[0]))


if __name__ == "__main__":
    estimate, p_value = evaluate(pd.read_csv(sys.argv[1]))
    print(f"AUC={estimate:.6f}, one-sided permutation p={p_value:.3f}")
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": estimate}, output, allow_nan=False)
