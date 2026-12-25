"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC of a sensor -> outcome classifier on NEW weeks of operation.

The file has no time column. In the original data the sensors drift slowly, so readings lie
along a one-dimensional path and the state comes in long runs along it. A random split then
puts neighbouring moments in both train and test, and the model just looks up the state of
its neighbours. So: recover the drift order and hold out whole contiguous stretches of it.
If no such drift is found, rows are treated as exchangeable and ordinary CV is used.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.manifold import Isomap
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

WINDOW = 15                  # readings used to measure smoothness along an ordering
DRIFT_THRESHOLD = 0.35       # median smooth-variance share; about 1/WINDOW for unordered rows
BLOCK_COUNTS = (5, 6, 7, 8)  # several block layouts, to reduce dependence on the boundaries
GAP = 0.02                   # share of rows dropped from training on each side of a test block


def smoothness(X):
    """Median over sensors of the variance share that survives a moving average."""
    var = X.var(0)
    keep = var > 0
    return float(np.median(uniform_filter1d(X, WINDOW, axis=0).var(0)[keep] / var[keep]))


def find_order(X):
    """Return (row order, smoothness) for the better of file order and recovered drift path."""
    std = X.std(0)
    Z = (X - X.mean(0)) / np.where(std > 0, std, 1)
    path = Isomap(n_neighbors=8, n_components=1).fit_transform(Z)[:, 0]
    candidates = [np.arange(len(X)), np.argsort(path, kind="stable")]
    scores = [smoothness(X[o]) for o in candidates]
    best = int(np.argmax(scores))
    return candidates[best], scores[best]


def fit_predict(X, y, train, test):
    model = ExtraTreesClassifier(n_estimators=300, random_state=0, n_jobs=-1)
    model.fit(X[train], y[train])
    return model.predict_proba(X[test])[:, list(model.classes_).index(1)]


def blocked_auc(X, y):
    """AUC inside each held-out stretch, weighted by its number of positive/negative pairs.

    Scores are not pooled across folds: each fold's model has a different base rate, which
    would distort the ranking between folds.
    """
    n, total, weight = len(y), 0.0, 0
    gap = int(GAP * n)
    for k in BLOCK_COUNTS:
        for test in np.array_split(np.arange(n), k):
            train = np.r_[0:max(test[0] - gap, 0), min(test[-1] + 1 + gap, n):n]
            pairs = int((y[test] == 1).sum()) * int((y[test] == 0).sum())
            if pairs == 0 or len(np.unique(y[train])) < 2:
                continue
            total += pairs * roc_auc_score(y[test], fit_predict(X, y, train, test))
            weight += pairs
    if weight == 0:
        print("No held-out stretch contains both states; AUC cannot be measured, writing 0.5.")
        return 0.5
    return total / weight


def random_auc(X, y):
    aucs = []
    for seed in range(3):
        pred = np.zeros(len(y))
        for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            pred[test] = fit_predict(X, y, train, test)
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def main(input_path, output_path):
    data = pd.read_csv(input_path).dropna(subset=["outcome"])
    y = data["outcome"].to_numpy().astype(int)
    sensors = data.filter(like="sensor_")
    X = sensors.fillna(sensors.median()).fillna(0).to_numpy(float)

    order, score = find_order(X)
    if score > DRIFT_THRESHOLD:
        measured = blocked_auc(X[order], y[order])
        # Below 0.5 here comes from extrapolating next to a run of the other state. It is not
        # usable information (do not flip the predictions), so report chance.
        auc = max(measured, 0.5)
        changes = int((np.diff(y[order]) != 0).sum())
        print(f"Drift found (smoothness {score:.2f}); state changes {changes} times along it.")
        print(f"Random-split AUC, inflated by time leakage: {random_auc(X, y):.3f}")
        print(f"Held-out-stretch AUC: {measured:.3f}; reported: {auc:.3f}")
    else:
        auc = random_auc(X, y)
        print(f"No drift found (smoothness {score:.2f}). Cross-validated AUC: {auc:.3f}")

    with open(output_path, "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
