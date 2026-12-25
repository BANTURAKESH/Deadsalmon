"""Estimate mouse-level AUC assuming 15 measurements per mouse."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, to_tree
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def infer_groups(x):
    # Only for reconstructing sampling units. No outcomes or IDs.
    t = np.arcsinh(3 * x / x.median().abs().clip(lower=.01))
    z = ((t - t.mean()) / t.std()).fillna(0).to_numpy()
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    coords = u * np.sqrt(s)
    for _ in range(4):
        nodes = to_tree(linkage(coords, "ward"), rd=True)[1]
        blocks = [node.pre_order() for node in nodes if node.count == 15]
        if not blocks:
            break
        # Downweight directions that vary strongly within replicate sets.
        b = z[blocks]
        r = (b - b.mean(axis=1, keepdims=True)).reshape(-1, z.shape[1])
        cov = r.T @ r / len(r) + .02 * z.T @ z / len(z)
        chol = np.linalg.cholesky(cov + .01 * np.eye(z.shape[1]))
        coords = np.linalg.solve(chol, z.T).T

    # Persistent missing proteins can identify additional complete sets.
    remaining = np.setdiff1d(np.arange(len(x)), np.ravel(blocks))
    missing = x.isna().to_numpy()
    patterns = missing[remaining][:, missing.mean(axis=0) >= .10]
    while len(remaining) >= 15:
        distances = (patterns[:, None] != patterns[None, :]).sum(axis=2)
        counts = (distances == 0).sum(axis=1)
        candidates = np.where(counts <= 15)[0]
        if not len(candidates):
            break
        seed = candidates[counts[candidates].argmax()]
        near = distances[seed] <= (0 if counts[seed] == 15 else 1)
        if near.sum() != 15:
            break
        blocks.append(remaining[near].tolist())
        remaining, patterns = remaining[~near], patterns[~near]
    return blocks


def estimate(data):
    x = data.filter(regex=r"^feature_[0-9]+$")
    blocks = infer_groups(x)
    labels = data.outcome.to_numpy()[blocks]
    # Exclude ambiguous sets as whole units.
    consistent = labels.min(axis=1) == labels.max(axis=1)
    y = labels[consistent, 0]
    means = np.array([x.iloc[b].mean().to_numpy() for b in blocks])[consistent]
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=.05, solver="liblinear"))
    splits = RepeatedStratifiedKFold(n_splits=5, n_repeats=30, random_state=42)
    scores = []
    for train, test in splits.split(means, y):
        model.fit(means[train], y[train])
        scores.append(roc_auc_score(y[test], model.decision_function(means[test])))
    print(f"{len(y)} inferred mice, {y.sum()} positive")
    return float(np.mean(scores))


if __name__ == "__main__":
    auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output)
