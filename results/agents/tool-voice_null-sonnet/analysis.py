"""AUC for predicting `outcome` in patients not seen during training.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has several recordings per person and no patient column. A row-wise split
puts the same voice in training and test and inflates the AUC. So:
  1. repeat recordings are inferred from the measurements alone (never the outcome);
  2. inferred people are kept within one cross-validation fold;
  3. because the inference is imperfect, the training rows most similar to any
     test row are also dropped.
Step 3 costs some training data, so the estimate leans slightly conservative.
The model settings are fixed in advance; nothing is tuned or selected on outcomes.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

MAX_PER_PERSON = 3  # neighbour agreement in data.csv drops to baseline after 2 partners
PURGE = 5           # nearest neighbours of each test row removed from training
FOLDS, REPEATS = 10, 3


def similarity(A):
    M = A - A.mean(1, keepdims=True)
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    C = M @ M.T
    np.fill_diagonal(C, -9)
    return C


def voice_similarity(Z):
    """Correlation between rows, up-weighting features that agree within likely repeats."""
    n = len(Z)
    C = similarity(Z)
    for _ in range(3):
        nearest = C.argmax(1)
        best = C[np.arange(n), nearest]
        keep = best > np.quantile(best, 0.4)
        stability = 1 - ((Z[keep] - Z[nearest[keep]]) ** 2).mean(0) / 2
        C = similarity(Z * np.clip(stability, 0, None) ** 2)
    return C


def infer_people(C):
    """Average-linkage clustering, capped in size, stopping at typical non-partner similarity."""
    n = len(C)
    threshold = np.median(-np.sort(-C, axis=1)[:, 5])
    i, j = np.triu_indices(n, 1)
    order = np.argsort(-C[i, j], kind="stable")
    label = np.arange(n)
    members = {k: [k] for k in range(n)}
    for k in order:
        if C[i[k], j[k]] < threshold:
            break
        a, b = label[i[k]], label[j[k]]
        if a == b or len(members[a]) + len(members[b]) > MAX_PER_PERSON:
            continue
        if C[np.ix_(members[a], members[b])].mean() < threshold:
            continue
        members[a] += members.pop(b)
        label[members[a]] = a
    return label


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    y = data["outcome"].to_numpy()
    features = data.filter(like="feature_")
    X = features.fillna(features.median()).fillna(0).to_numpy(float)
    # Rank-to-normal transform uses no outcomes and makes features comparable.
    Z = norm.ppf((rankdata(X, axis=0) - 0.5) / len(X))

    C = voice_similarity(Z)
    people = infer_people(C)
    neighbours = np.argsort(-C, axis=1)[:, :PURGE]

    aucs = []
    for seed in range(REPEATS):
        pred = np.zeros(len(y))
        folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
        for train, test in folds.split(Z, y, people):
            train = np.setdiff1d(train, neighbours[test].ravel())
            model = ExtraTreesClassifier(
                n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=2
            )
            model.fit(Z[train], y[train])
            pred[test] = model.predict_proba(Z[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))

    with open(output_path, "w") as f:
        json.dump({"auc": round(float(np.mean(aucs)), 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
