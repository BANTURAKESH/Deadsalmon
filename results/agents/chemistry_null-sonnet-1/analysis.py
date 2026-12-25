"""Predict `outcome` from blood metabolite levels; report the AUC expected on new people.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no person identifier, but one person can contribute several samples.
Samples from one person share a metabolic "fingerprint", so if they are split
between training and test the model can recognise the person and the AUC is
inflated. We therefore infer likely same-person groups from the features alone
(the outcome is never used for this) and keep each group within one fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

N_REPEATS = 5
N_FOLDS = 5


def load(path):
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c.startswith("feature_")]
    X = np.nan_to_num(df[cols].to_numpy(dtype=float))  # 0 = not detected
    return X, df["outcome"].to_numpy(dtype=int)


def preprocess(X, ref):
    """Return [depth-corrected levels, detected flags]; molecule means come from `ref`."""
    det = X > 0
    ref_det = ref > 0
    mean = (ref * ref_det).sum(0) / np.maximum(ref_det.sum(0), 1)
    levels = np.where(det & ref_det.any(0), X - mean, 0.0)
    # Remove each sample's overall offset (dilution / loading differences).
    offset = levels.sum(1) / np.maximum(det.sum(1), 1)
    levels = levels - offset[:, None] * det
    return np.hstack([levels, det.astype(float)])


def person_groups(X):
    """Link each sample to its most similar sample, plus any unusually similar pair.

    The leading principal components (detection depth and other broad effects
    shared by many people) are removed first so individual fingerprints show.
    """
    n = len(X)
    M = preprocess(X, X)
    half = X.shape[1]
    for block in (M[:, :half], M[:, half:]):
        block -= block.mean(0)
        sd = block.std(0)
        block /= np.where(sd > 0, sd, 1)
    U, s, Vt = np.linalg.svd(M - M.mean(0), full_matrices=False)
    sim = np.mean([np.corrcoef((U[:, k:] * s[k:]) @ Vt[k:]) for k in (3, 5, 10)], axis=0)

    off = sim[np.triu_indices(n, 1)]
    centre = np.median(off)
    spread = 1.4826 * np.median(np.abs(off - centre))
    np.fill_diagonal(sim, -np.inf)
    adj = sim > centre + 5 * spread
    adj[np.arange(n), sim.argmax(1)] = True
    return connected_components(adj, directed=False)[1]


def cross_validated_auc(X, y, groups):
    aucs = []
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=rep)
        pred = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            A = preprocess(X[tr], X[tr])
            B = preprocess(X[te], X[tr])
            # Fixed ensemble and settings: nothing is tuned on the test folds.
            linear = LogisticRegression(C=0.003, max_iter=5000).fit(A, y[tr])
            trees = ExtraTreesClassifier(
                n_estimators=300, max_features="sqrt", min_samples_leaf=3,
                random_state=rep, n_jobs=-1,
            ).fit(A, y[tr])
            pred[te] = (linear.predict_proba(B)[:, 1] + trees.predict_proba(B)[:, 1]) / 2
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def main(in_path, out_path):
    X, y = load(in_path)
    auc = cross_validated_auc(X, y, person_groups(X))
    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
