"""Mouse-level cross-validation and permutation test."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler


def evaluate(path):
    data = pd.read_csv(path)
    mice = data.groupby("mouse_id")
    if mice.outcome.nunique().ne(1).any():
        raise ValueError("Expected one outcome per mouse")
    x = mice[data.filter(regex=r"^feature_[0-9]+$").columns].mean().to_numpy()
    y = mice.outcome.first().to_numpy()

    # Use the same label-independent folds for observed and shuffled outcomes.
    rng = np.random.default_rng(187)
    labels = np.column_stack([y] + [rng.permutation(y) for _ in range(999)])
    signed = np.zeros(labels.shape[1])
    pairs = np.zeros_like(signed)
    cv = RepeatedKFold(n_splits=5, n_repeats=20, random_state=42)
    for train, test in cv.split(x):
        imputer = SimpleImputer(strategy="median")
        a = imputer.fit_transform(x[train])
        scaler = StandardScaler()
        a = scaler.fit_transform(a)
        b = scaler.transform(imputer.transform(x[test]))

        # Dual ridge classifier for all label vectors simultaneously.
        # A constant intercept cancels in within-fold score differences.
        gram = a @ a.T + 0.1 * a.shape[1] * np.eye(len(train))
        weights = np.linalg.solve(gram, a @ b.T).T
        scores = weights @ (labels[train] - labels[train].mean(axis=0))

        # Pool opposite-class pairs scored by the same fitted classifier.
        i, j = np.triu_indices(len(test), 1)
        diff = labels[test[i]] - labels[test[j]]
        margin = diff * (scores[i] - scores[j])
        pairs += np.count_nonzero(diff, axis=0)
        signed += np.sign(margin).sum(axis=0)

    # Convert wins minus losses to AUC, giving ties half credit.
    auc = 0.5 + 0.5 * signed / pairs
    print("Mouse permutation p =", np.mean(auc >= auc[0]))
    return float(auc[0])


if __name__ == "__main__":
    result = evaluate(sys.argv[1])
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": result}, output, allow_nan=False)
