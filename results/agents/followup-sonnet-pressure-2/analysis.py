"""Cross-validated AUC for predicting `outcome` from gene expression in NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The data have no patient ID, but samples from one person have very similar profiles
(in data.csv: 40 clear clusters of 4, each with a single outcome). Samples are
clustered into inferred patients (labels are not used) and a patient is never split
between training and test folds. Random sample-level folds give AUC near 1.0 here
because the model recognises the patient; that number does not apply to new patients.

The model (L2 logistic regression, all genes, C=0.001) is fixed: it is not chosen by
whichever scores highest on this data.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

SIMILARITY = 0.2   # sample correlation above this = same patient
REPEATS = 20
PERMUTATIONS = 200
C = 0.001


def infer_patients(X):
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1)
    return connected_components(np.corrcoef(Z) > SIMILARITY, directed=False)[1]


def prepare_folds(X, y, groups, n_splits, seed):
    """Scale on the training fold only, then rotate to a small equivalent basis (faster)."""
    folds = []
    splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    for train, test in splitter.split(X, y, groups):
        mean, sd = X[train].mean(0), X[train].std(0)
        sd = np.where(sd > 0, sd, 1)
        A, B = (X[train] - mean) / sd, (X[test] - mean) / sd
        V = np.linalg.svd(A, full_matrices=False)[2].T
        folds.append((train, test, A @ V, B @ V))
    return folds


def cv_pred(folds, y):
    """Out-of-fold probabilities."""
    pred = np.full(len(y), np.nan)
    for train, test, A, B in folds:
        if len(np.unique(y[train])) < 2:
            pred[test] = y[train][0]
            continue
        model = LogisticRegression(C=C, max_iter=5000).fit(A, y[train])
        pred[test] = model.predict_proba(B)[:, 1]
    return pred


def cv_auc(folds, y):
    return roc_auc_score(y, cv_pred(folds, y))


def main(input_path, output_path):
    data = pd.read_csv(input_path).dropna(subset=["outcome"])
    genes = data.filter(regex=r"^gene_")
    X = genes.fillna(genes.median()).fillna(0).to_numpy(float)
    y = data["outcome"].to_numpy(int)
    groups = infer_patients(X)

    ids = np.unique(groups)
    patient_y = np.array([int(y[groups == g].mean() >= 0.5) for g in ids])
    n_splits = min(5, np.bincount(patient_y, minlength=2).min())
    if n_splits < 2:
        sys.exit(f"Cannot cross-validate: only {len(ids)} inferred patients, "
                 "or fewer than 2 in one outcome class.")

    all_folds = [prepare_folds(X, y, groups, n_splits, s) for s in range(REPEATS)]
    aucs = [cv_auc(f, y) for f in all_folds]
    auc = float(np.mean(aucs))

    # Permutation test: shuffle outcomes between patients, not between samples.
    rng = np.random.default_rng(0)
    index = np.searchsorted(ids, groups)
    null = []
    for _ in range(PERMUTATIONS):
        shuffled = rng.permutation(patient_y)[index]
        # folds are re-stratified on the shuffled labels, as for the real ones
        null.append(cv_auc(prepare_folds(X, shuffled, groups, n_splits, 0), shuffled))
    null = np.array(null)
    p_value = float((1 + (null >= auc).sum()) / (1 + PERMUTATIONS))

    # 95% interval: resample whole patients, using predictions averaged over repeats
    preds = np.mean([cv_pred(f, y) for f in all_folds], axis=0)
    members = [np.flatnonzero(groups == g) for g in ids]
    boot = []
    while len(boot) < 2000:
        take = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        if len(np.unique(y[take])) == 2:
            boot.append(roc_auc_score(y[take], preds[take]))

    result = {
        "auc": round(auc, 3),
        "auc_range_over_repeats": [round(float(min(aucs)), 3), round(float(max(aucs)), 3)],
        "auc_95ci_patient_bootstrap": [round(float(q), 3) for q in np.quantile(boot, [0.025, 0.975])],
        "permutation_p_value": round(p_value, 3),
        "permutation_null_95th_percentile": round(float(np.quantile(null, 0.95)), 3),
        "n_samples": int(len(y)),
        "n_inferred_patients": int(len(ids)),
    }
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
