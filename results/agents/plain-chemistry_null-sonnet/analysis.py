"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predicts `outcome` from the feature_* columns and estimates the AUC on NEW PEOPLE.

The file has no person identifier, but it can hold several samples from one person.
If those are split between training and test, a model can score well by recognising
the person. So samples with matching chemical profiles are first grouped (using the
features only, never the outcome), and each group is kept within a single fold.
The model is fixed in advance: nothing is tuned or selected on the test folds.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_FOLDS = 5
N_REPEATS = 20


def infer_groups(X):
    """Link each sample to its closest match; linked samples form one group."""
    detected = X > 0
    n_det = detected.sum(0)
    level = np.where(detected, X, 0.0)
    mean = level.sum(0) / np.maximum(n_det, 1)
    var = (np.where(detected, X - mean, 0.0) ** 2).sum(0) / np.maximum(n_det, 1)
    z = np.where(detected, (X - mean) / np.sqrt(var + 1e-12), 0.0)  # not detected -> 0
    d = detected.astype(float)
    d = (d - d.mean(0)) / (d.std(0) + 1e-9)
    M = np.hstack([z, d])
    M -= M.mean(0)
    U, S, Vt = np.linalg.svd(M, full_matrices=False)

    # Remove the few broad trends shared by many samples, which hide the
    # person-specific pattern, and average over several choices of how many.
    sim = 0
    for k in (3, 5, 10):
        k = min(k, len(X) // 4)
        sim = sim + np.corrcoef(M - (U[:, :k] * S[:k]) @ Vt[:k]) / 3
    np.fill_diagonal(sim, -np.inf)

    n = len(X)
    links = csr_matrix((np.ones(n), (np.arange(n), sim.argmax(1))), shape=(n, n))
    return connected_components(links, directed=False)[1]


def cross_validated_auc(X, y, groups):
    """Mean out-of-fold AUC over repeated group-wise cross-validation."""
    features = np.hstack([X, (X > 0).astype(float)])
    aucs = []
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=rep)
        pred = np.zeros(len(y))
        for train, test in cv.split(features, y, groups):
            linear = make_pipeline(StandardScaler(),
                                   LogisticRegression(C=0.001, max_iter=5000))
            forest = RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                            min_samples_leaf=3, random_state=rep,
                                            n_jobs=-1)
            for model in (linear, forest):
                model.fit(features[train], y[train])
                pred[test] += model.predict_proba(features[test])[:, 1] / 2
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def load(path):
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c.startswith("feature_")]
    X = df[cols].fillna(0).to_numpy(float)
    y = df["outcome"].to_numpy(int)
    return X, y


def main(inp, out):
    X, y = load(inp)
    auc = cross_validated_auc(X, y, infer_groups(X))
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
