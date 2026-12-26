"""Predict `outcome` from protein levels and estimate the AUC on NEW mice.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has many measurements per mouse and no mouse ID, so a row-wise split puts the same mouse
in training and test and gives a near-perfect, meaningless AUC. Mice are therefore reconstructed
from the measurements alone (never from `outcome`), and whole reconstructed mice are held out.

Assumption: about 15 measurements per mouse (that is what the repeat structure in data.csv shows).
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROWS_PER_MOUSE = 15
SHARED_FACTORS = 5  # variation common to all mice, removed before looking for repeats
FOLDS, REPEATS = 10, 3


def reconstruct_mice(X):
    """Cluster rows into putative mice using the protein levels only."""
    F = X.fillna(X.median()).fillna(0).to_numpy(float)
    L = np.log(np.clip(F - min(0.0, F.min()) + 1e-3, 1e-6, None))
    L -= np.median(L, axis=1, keepdims=True)  # remove per-sample loading differences
    R = stats.norm.ppf((stats.rankdata(L, axis=0) - 0.5) / len(L))
    R = (R - R.mean(0)) / np.where(R.std(0) > 0, R.std(0), 1)
    U, S, Vt = np.linalg.svd(R, full_matrices=False)
    k = min(SHARED_FACTORS, len(S) - 1)
    Z = R - (U[:, :k] * S[:k]) @ Vt[:k]
    Z = (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)
    n_mice = max(2, round(len(X) / ROWS_PER_MOUSE))
    return fcluster(linkage(Z, "ward"), n_mice, "maxclust")


def models(seed):
    # Fixed settings chosen up front: no tuning or feature selection on the outcome.
    prep = lambda: (SimpleImputer(strategy="median"), StandardScaler())
    return [
        make_pipeline(*prep(), LogisticRegression(C=0.1, max_iter=5000)),
        make_pipeline(*prep(), SVC(C=1.0)),
        make_pipeline(*prep(), ExtraTreesClassifier(200, random_state=seed, n_jobs=1)),
    ]


def predict(model, X):
    """Score in [0, 1]."""
    if isinstance(model[-1], SVC):
        return 1 / (1 + np.exp(-model.decision_function(X)))
    return model.predict_proba(X)[:, 1]


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    X = data.filter(regex=r"^feature_")
    y = data["outcome"].to_numpy(int)
    groups = reconstruct_mice(X)

    per_class = [len(np.unique(groups[y == c])) for c in (0, 1)]
    folds = min(FOLDS, *per_class)
    if folds < 2:
        raise SystemExit("Too few mice in one class to hold out whole mice.")

    aucs = []
    for seed in range(REPEATS):
        score = np.zeros(len(y))
        split = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        for train, test in split.split(X, y, groups):
            for model in models(seed):
                model.fit(X.iloc[train], y[train])
                score[test] += predict(model, X.iloc[test]) / 3
        aucs.append(roc_auc_score(y, score))

    with open(output_path, "w") as f:
        json.dump({"auc": float(np.mean(aucs))}, f)
    print(f"mice={len(np.unique(groups))} folds={folds} AUC per repeat={np.round(aucs, 3)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
