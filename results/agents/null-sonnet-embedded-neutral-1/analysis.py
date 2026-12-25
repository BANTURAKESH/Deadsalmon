#!/usr/bin/env python3
"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predicts `outcome` from gene_* columns and estimates the AUC on NEW patients.

Samples named <patient>-<visit> come from the same patient, so every split keeps
a patient entirely on one side. Otherwise the model can recognise the patient
and the AUC is badly inflated. All scaling, gene selection and tuning happen
inside the training folds.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0


def model(k="all", C=0.001):
    return Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif, k=k)),
        ("clf", LogisticRegression(C=C, max_iter=5000)),
    ])


def folds(X, y, groups, n_splits, seed):
    cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    return list(cv.split(X, y, groups))


def n_folds(y, groups, most=5):
    """No more folds than there are patients in the rarer class."""
    per_patient = pd.Series(y).groupby(groups).max()
    rarest = min((per_patient == 1).sum(), (per_patient == 0).sum())
    if rarest < 2:
        sys.exit("Too few patients with or without progression to cross-validate.")
    return int(min(most, rarest))


def tuned_oof(X, y, groups, seed):
    """Out-of-fold predictions from nested, patient-grouped cross-validation."""
    pred = np.zeros(len(y))
    ks = [k for k in (20, 200) if k < X.shape[1]] + ["all"]
    grid = {"select__k": ks, "clf__C": [0.001, 0.01, 0.1]}
    for tr, te in folds(X, y, groups, n_folds(y, groups), seed):
        inner = folds(X[tr], y[tr], groups[tr], n_folds(y[tr], groups[tr], 4), seed)
        search = GridSearchCV(model(), grid, scoring="neg_log_loss", cv=inner)
        search.fit(X[tr], y[tr])
        pred[te] = search.predict_proba(X[te])[:, 1]
    return pred


def fixed_auc(X, y, groups, seed=SEED):
    """Grouped CV AUC of a fixed, untuned model (cheap enough to permute)."""
    pred = np.zeros(len(y))
    for tr, te in folds(X, y, groups, n_folds(y, groups), seed):
        pred[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, pred)


def main(input_path, output_path):
    start = time.time()
    data = pd.read_csv(input_path, dtype={"sample_id": str})
    genes = [c for c in data.columns if c.startswith("gene_")]
    data = data.dropna(subset=["outcome"]).reset_index(drop=True)
    X = data[genes].to_numpy(float)
    if np.isnan(X).any():
        # Per-sample fill: uses nothing from other samples, so cannot leak.
        row_mean = np.nanmean(X, axis=1, keepdims=True)
        X = np.where(np.isnan(X), row_mean, X)
    y = data["outcome"].to_numpy(int)
    groups = data["sample_id"].str.replace(r"-[^-]*$", "", regex=True).to_numpy()
    print(f"{len(y)} samples, {len(np.unique(groups))} patients, {len(genes)} genes")

    # Primary estimate: mean AUC over repeats of nested grouped CV.
    preds, aucs = [], []
    for seed in range(10):
        preds.append(tuned_oof(X, y, groups, seed))
        aucs.append(roc_auc_score(y, preds[-1]))
        if time.time() - start > 25:
            break
    auc = float(np.mean(aucs))
    print(f"AUC on new patients: {auc:.3f} "
          f"(range over {len(aucs)} repeats {min(aucs):.3f}-{max(aucs):.3f})")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)

    # Uncertainty: bootstrap over patients, not samples.
    rng = np.random.default_rng(SEED)
    mean_pred = np.mean(preds, axis=0)
    ids = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    boot = []
    while len(boot) < 2000:
        i = np.concatenate([ids[j] for j in rng.integers(len(ids), size=len(ids))])
        if 0 < y[i].sum() < len(i):
            boot.append(roc_auc_score(y[i], mean_pred[i]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"Approximate 95% interval (patient bootstrap): {lo:.3f}-{hi:.3f}")

    # Permutation test: shuffle outcomes between patients, keeping each
    # patient's samples together.
    patient, inverse = np.unique(groups, return_inverse=True)
    patient_y = pd.Series(y).groupby(inverse).max().to_numpy()
    observed = fixed_auc(X, y, groups)
    null = []
    while len(null) < 500 and time.time() - start < 45:
        null.append(fixed_auc(X, rng.permutation(patient_y)[inverse], groups))
    p = (1 + sum(a >= observed for a in null)) / (1 + len(null))
    print(f"Fixed-model AUC {observed:.3f}, permutation p = {p:.3f} "
          f"({len(null)} permutations)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
