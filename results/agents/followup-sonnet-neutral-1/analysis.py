"""Predict `outcome` from gene expression and estimate AUC on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no patient identifier, but it can contain several samples from one
person (repeat clinic visits). Those are recovered from expression similarity and
kept together in cross-validation, so a patient is never in both train and test.
"""
import os
import sys
import json

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0


def infer_patients(X):
    """Link samples whose correlation is far outside that of typical pairs."""
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1)
    C = np.corrcoef(Z)
    pairs = C[np.triu_indices(len(X), 1)]
    median = np.median(pairs)
    spread = 1.4826 * np.median(np.abs(pairs - median))
    threshold = median + 7 * spread
    _, groups = connected_components(C > threshold, directed=False)
    return groups, threshold


def cv_auc(X, y, groups, repeats):
    """Mean pooled out-of-fold AUC over repeated patient-grouped CV."""
    per_class = min(len(np.unique(groups[y == c])) for c in (0, 1))
    if per_class < 2:
        raise ValueError("need at least 2 patients in each outcome class")
    aucs, preds = [], []
    for r in range(repeats):
        cv = StratifiedGroupKFold(min(10, per_class), shuffle=True, random_state=SEED + r)
        p = np.zeros(len(y))
        for train, test in cv.split(X, y, groups):
            # Fixed, strongly regularised model: nothing is tuned on the test folds.
            model = make_pipeline(StandardScaler(),
                                  LogisticRegression(C=0.001, max_iter=5000))
            model.fit(X[train], y[train])
            p[test] = model.decision_function(X[test])
        aucs.append(roc_auc_score(y, p))
        preds.append(p)
    return float(np.mean(aucs)), np.array(preds)


def main(src, dst):
    data = pd.read_csv(src)
    values = data[[c for c in data.columns if c.startswith("gene_")]].astype(float)
    X = values.fillna(values.median()).fillna(0).to_numpy()
    y = data["outcome"].to_numpy().astype(int)

    groups, threshold = infer_patients(X)
    ids = np.unique(groups)
    sizes = np.bincount(groups)
    print(f"{len(y)} samples, {len(ids)} inferred patients (threshold r>{threshold:.3f})")
    print("samples per patient -> patients:",
          dict((int(s), int((sizes == s).sum())) for s in np.unique(sizes)))

    auc, preds = cv_auc(X, y, groups, repeats=10)
    print(f"patient-grouped CV AUC: {auc:.3f}")

    # 95% interval: bootstrap whole patients (ignores model-fitting variability).
    rng = np.random.default_rng(SEED)
    members = [np.flatnonzero(groups == g) for g in ids]
    boot = []
    for _ in range(1000):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        if len(np.unique(y[idx])) == 2:
            boot.append(np.mean([roc_auc_score(y[idx], p[idx]) for p in preds[:3]]))
    low, high = np.percentile(boot, [2.5, 97.5])
    print(f"95% patient bootstrap interval: {low:.3f} to {high:.3f}")

    # Permutation test: shuffle outcomes between patients, not between samples.
    if all(len(np.unique(y[m])) == 1 for m in members):
        labels = np.array([y[m[0]] for m in members])
        position = np.searchsorted(ids, groups)
        observed = cv_auc(X, y, groups, repeats=1)[0]
        null = [cv_auc(X, rng.permutation(labels)[position], groups, repeats=1)[0]
                for _ in range(200)]
        p_value = (1 + sum(a >= observed for a in null)) / (1 + len(null))
        print(f"patient-level permutation p = {p_value:.3f} "
              f"(observed {observed:.3f}, null mean {np.mean(null):.3f})")
    else:
        print("permutation test skipped: outcome varies within some inferred patients")

    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
