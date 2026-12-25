#!/usr/bin/env python3
"""Estimate the AUC of predicting `outcome` from gene expression in NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

sample_id is read as <patient>-<visit>. Samples from one patient look alike, so
every split (outer evaluation and inner tuning) keeps a patient's samples
together. Scaling, gene selection and tuning are fitted on training folds only.
The AUC is the mean over repeated patient-grouped cross-validation; it is not
flipped or clipped, so values near (or below) 0.5 mean no predictive ability.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

N_REPEATS = 10
N_GENES = (20, 200, None)        # None = all genes
CS = (0.001, 0.01, 0.1)


def patient_ids(sample_id):
    # Drop a trailing "-<visit>" only if what remains still looks like an ID
    # (contains a digit), so that IDs such as "S-001" are left whole.
    return sample_id.astype(str).str.strip().str.replace(
        r"^(.*\d.*)-\d+$", r"\1", regex=True).to_numpy()


def splits(y, groups, n_splits, seed):
    per_class = [len(np.unique(groups[y == c])) for c in (0, 1)]
    k = min(n_splits, *per_class)
    if k < 2:
        raise ValueError("need at least 2 patients in each outcome class")
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    return cv.split(np.zeros(len(y)), y, groups)


def fit_predict(X, y, groups, train, test):
    """Return test predictions for every (n_genes, C) candidate."""
    Xtr, Xte, ytr = X[train], X[test], y[train]
    mean, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    Xtr, Xte = (Xtr - mean) / sd, (Xte - mean) / sd
    # each patient gets the same total weight, however many samples they gave
    _, inverse, counts = np.unique(groups[train], return_inverse=True,
                                   return_counts=True)
    weight = 1 / counts[inverse]
    weight *= len(weight) / weight.sum()
    order = np.argsort(-np.nan_to_num(f_classif(Xtr, ytr)[0]))
    out = {}
    for k in N_GENES:
        cols = order[:k]
        for c in CS:
            model = LogisticRegression(C=c, max_iter=5000)
            model.fit(Xtr[:, cols], ytr, sample_weight=weight)
            out[k, c] = model.decision_function(Xte[:, cols])
    return out


def nested_cv_predictions(X, y, groups, seed):
    pred = np.zeros(len(y))
    for train, test in splits(y, groups, 5, seed):
        loss = {}
        for a, b in splits(y[train], groups[train], 4, seed):
            inner = fit_predict(X, y, groups, train[a], train[b])
            for key, score in inner.items():
                # log loss on held-out patients
                ll = np.logaddexp(0, -score * (2 * y[train[b]] - 1)).sum()
                loss[key] = loss.get(key, 0) + ll
        best = min(loss, key=loss.get)
        score = fit_predict(X, y, groups, train, test)[best]
        pred[test] = 1 / (1 + np.exp(-score))
    return pred


def load(path):
    data = pd.read_csv(path)
    data = data.dropna(subset=["outcome"]).reset_index(drop=True)
    genes = data.filter(regex=r"^gene_")
    genes = genes.fillna(genes.median()).fillna(0)
    y = data["outcome"].to_numpy().astype(int)
    return genes.to_numpy(float), y, patient_ids(data["sample_id"])


def main(input_path, output_path):
    X, y, groups = load(input_path)
    aucs = [roc_auc_score(y, nested_cv_predictions(X, y, groups, seed))
            for seed in range(N_REPEATS)]
    auc = float(np.mean(aucs))
    print(f"{len(y)} samples, {len(np.unique(groups))} patients; "
          f"AUC {auc:.3f} (range over repeats {min(aucs):.3f}-{max(aucs):.3f})")
    with open(output_path, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
