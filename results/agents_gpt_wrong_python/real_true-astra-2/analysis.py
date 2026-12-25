"""Estimate recording-level discrimination with nearest-neighbor exclusions."""
import json
import os
import sys

# Some macOS installations put the scientific packages in Anaconda only.
from importlib.util import find_spec

if __name__ == "__main__" and find_spec("pandas") is None:
    python = "/opt/anaconda3/bin/python3"
    if os.path.isfile(python) and not os.path.samefile(python, sys.executable):
        os.execv(python, [python, *sys.argv])

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.svm import SVC


def training_percentiles(x, train):
    """Map each column to its midrank in the training distribution."""
    reference = np.sort(x[train], axis=0)
    scaled = np.empty_like(x)
    for col, (values, ref) in enumerate(zip(x.T, reference.T)):
        scaled[:, col] = (ref.searchsorted(values, "left")
                          + ref.searchsorted(values, "right")) / (2 * len(train))
    return scaled


def estimate(data, neighbors=10):
    features = data.filter(regex=r"^feature_[0-9]+$")
    # Global ranks are only for split construction. No labels or IDs enter
    # the similarity calculation. Exclude a wider neighborhood than a pair
    # of suspected repeats since speaker identity is uncertain.
    ranks = features.rank(pct=True).fillna(0.5).to_numpy()
    distances = cdist(ranks, ranks, metric="sqeuclidean")
    np.fill_diagonal(distances, np.inf)
    nearest = distances.argsort(axis=1)[:, :neighbors]
    x = features.to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    scores = np.empty(len(y))
    # Small test batches limit the total training data lost to exclusions.
    folds = KFold(min(60, len(y)), shuffle=True, random_state=42)
    for train, test in folds.split(x):
        train = np.setdiff1d(train, nearest[test])
        z = training_percentiles(x, train)
        model = SVC(C=2, kernel="rbf", gamma="scale")
        model.fit(z[train], y[train])
        scores[test] = model.decision_function(z[test])
    return float(roc_auc_score(y, scores))


if __name__ == "__main__":
    auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
        output.write("\n")
