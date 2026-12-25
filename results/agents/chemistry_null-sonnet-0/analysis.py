"""Predict `outcome` and estimate the AUC on NEW PEOPLE.  Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no person ID, but some people appear to have given more than one sample. If one of
a person's samples is in training and another in test, the model can recognise the person and the
AUC is inflated. So person groups are inferred from the features alone (never from the outcome),
and each group is kept wholly inside one cross-validation fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def infer_groups(X):
    """Link each sample to its most similar sample, after removing broad shared variation."""
    n = len(X)
    seen = X > 0
    count = np.maximum(seen.sum(0), 1)
    mean = X.sum(0) / count
    sd = np.sqrt(((X - mean) ** 2 * seen).sum(0) / count)
    Z = np.where(seen & (sd > 0), (X - mean) / np.where(sd > 0, sd, 1), 0.0)
    k = min(10, n // 10)  # leading components reflect batch/dilution/physiology, not identity

    def similarity(M):
        U, s, Vt = np.linalg.svd(M - M.mean(0), full_matrices=False)
        R = (U[:, k:] * s[k:]) @ Vt[k:]
        R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-12
        C = R @ R.T
        np.fill_diagonal(C, -np.inf)
        return C, R

    C, R = similarity(Z)
    for _ in range(3):  # up-weight molecules that agree within confidently matched pairs
        nn = C.argmax(1)
        i = np.flatnonzero((nn[nn] == np.arange(n)) & (np.arange(n) < nn))
        if len(i) < 10:
            break
        Rs = R / (R.std(0) + 1e-12)
        w = np.clip((Rs[i] * Rs[nn[i]]).mean(0), 0, None)
        if w.sum() == 0:
            break
        C, R = similarity(Z * np.sqrt(w / w.mean()))

    nn = C.argmax(1)
    link = np.arange(n)[None, :] == nn[:, None]
    groups = connected_components(link, directed=False)[1]
    if np.bincount(groups).max() > max(10, n // 10):  # chaining: keep mutual matches only
        groups = connected_components(link & link.T, directed=False)[1]
    return groups


def cross_validated_auc(X, y, groups, repeats=5):
    """Grouped 5-fold CV of a fixed (untuned) logistic regression + random forest average."""
    weight = 1.0 / np.bincount(groups)[groups]  # each inferred person counts once
    aucs = []
    for seed in range(repeats):
        pred = np.zeros(len(y))
        for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
            models = [
                make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=5000)),
                RandomForestClassifier(300, random_state=seed, n_jobs=-1),
            ]
            for m in models:
                pred[test] += m.fit(X[train], y[train]).predict_proba(X[test])[:, 1] / len(models)
        aucs.append(roc_auc_score(y, pred, sample_weight=weight))
    return float(np.mean(aucs))


def load(path):
    d = pd.read_csv(path)
    X = d.filter(regex=r"^feature_").fillna(0).to_numpy(float)
    return X, d["outcome"].to_numpy(int)


def main(inp, out):
    X, y = load(inp)
    auc = cross_validated_auc(X, y, infer_groups(X))
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
