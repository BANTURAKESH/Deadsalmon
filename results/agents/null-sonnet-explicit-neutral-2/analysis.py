"""Predict `outcome` from gene expression and estimate AUC on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Each patient gives several samples that look alike, so all samples from one
patient are always kept on the same side of every train/test split. Splitting by
sample lets a model recognise the patient and gives a badly inflated AUC.

The model is fixed in advance (not chosen by its score): the average of two
logistic regressions, one on all genes and one on the 50 genes most associated
with outcome. Gene selection and scaling are refitted inside each training fold.

OUTPUT.json holds {"auc": ...}. A patient-bootstrap interval and a
patient-level permutation test are printed for interpretation.
"""
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
REPEATS = 10
PERMUTATIONS = 200
BOOTSTRAPS = 2000
PERMUTATION_SECONDS = 25  # stop early on large files to stay under a minute


def models(n_genes):
    prep = lambda: (SimpleImputer(strategy="median", keep_empty_features=True),
                    StandardScaler())
    return [
        make_pipeline(*prep(), LogisticRegression(C=0.001, max_iter=2000)),
        make_pipeline(*prep(), SelectKBest(f_classif, k=min(50, n_genes)),
                      LogisticRegression(C=0.01, max_iter=2000)),
    ]


def out_of_fold(X, y, groups, n_splits, seed):
    pred = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    for train, test in cv.split(X, y, groups):
        if len(np.unique(y[train])) < 2:
            pred[test] = y[train].mean()
            continue
        ms = models(X.shape[1])
        pred[test] = np.mean(
            [m.fit(X[train], y[train]).predict_proba(X[test])[:, 1] for m in ms], axis=0)
    return pred


def main(input_path, output_path):
    start = time.time()
    data = pd.read_csv(input_path, dtype={"patient_id": str, "sample_id": str})
    data = data.dropna(subset=["outcome", "patient_id"])
    X = data.filter(regex=r"^gene_").to_numpy(dtype=float)
    y = data["outcome"].to_numpy(dtype=int)
    patients, groups = np.unique(data["patient_id"].to_numpy(dtype=str), return_inverse=True)

    per_class = [len(np.unique(groups[y == c])) for c in (0, 1)]
    if min(per_class) < 2:
        sys.exit("Need at least 2 patients with each outcome to estimate AUC.")
    n_splits = min(5, *per_class)

    preds = [out_of_fold(X, y, groups, n_splits, s) for s in range(REPEATS)]
    auc = float(np.mean([roc_auc_score(y, p) for p in preds]))
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"{len(y)} samples, {len(patients)} patients, {X.shape[1]} genes")
    print(f"AUC on unseen patients: {auc:.3f}")

    # Uncertainty: resample whole patients.
    rng = np.random.default_rng(0)
    rows = [np.flatnonzero(groups == i) for i in range(len(patients))]
    mean_pred = np.mean(preds, axis=0)
    boot = []
    for _ in range(BOOTSTRAPS):
        idx = np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])
        if len(np.unique(y[idx])) == 2:
            boot.append(roc_auc_score(y[idx], mean_pred[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"Approximate 95% interval (patient bootstrap): {lo:.2f} to {hi:.2f}")

    # Permutation test: shuffle outcomes between patients, keeping each
    # patient's samples together (patients are swapped within equal size).
    observed = roc_auc_score(y, preds[0])
    sizes = np.array([len(r) for r in rows])
    null = []
    t0 = time.time()
    while len(null) < PERMUTATIONS and time.time() - t0 < PERMUTATION_SECONDS:
        source = np.arange(len(rows))
        for s in np.unique(sizes):
            same = np.flatnonzero(sizes == s)
            source[same] = rng.permutation(same)
        y_perm = np.empty_like(y)
        for i, r in enumerate(rows):
            y_perm[r] = y[rows[source[i]]]
        if min(len(np.unique(groups[y_perm == c])) for c in (0, 1)) < 2:
            continue
        null.append(roc_auc_score(y_perm, out_of_fold(X, y_perm, groups, n_splits, 0)))
    p = (1 + sum(a >= observed for a in null)) / (1 + len(null))
    print(f"Permutation p-value: {p:.3f} ({len(null)} permutations; "
          f"null 95th percentile AUC {np.percentile(null, 95):.2f})")
    print(f"Run time: {time.time() - start:.1f} s")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
