"""Estimate the AUC on NEW patients for predicting `outcome` from ECG features.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
Optional diagnostics (slower, printed only): add --diagnostics N_PERMUTATIONS

Patients have several recordings, so every cross-validation split is by patient.
One model, fixed in advance (no tuning or model selection on the CV score): the
mean of a strongly regularised logistic regression and an extra-trees forest.
Imputation and scaling are fitted on the training folds only.
AUC = mean over held-out folds and repeats of the recording-level AUC.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

SEED = 0
REPEATS = 10
FOLDS = 5


def load(path):
    d = pd.read_csv(path)
    features = [c for c in d.columns if c.startswith("feature_")]
    X = d[features].astype(float).replace([np.inf, -np.inf], np.nan)
    # Many columns are exact copies (e.g. the beat count): keep one of each,
    # otherwise that one quantity dominates. This does not use the outcome.
    X = X.loc[:, ~X.T.duplicated()]
    return X.to_numpy(), d["outcome"].astype(int).to_numpy(), d["patient_id"].astype(str).to_numpy()


def fit_predict(Xtr, ytr, Xte, seed):
    linear = make_pipeline(
        SimpleImputer(strategy="median"),
        VarianceThreshold(),
        QuantileTransformer(n_quantiles=min(100, len(ytr)), output_distribution="normal"),
        StandardScaler(),
        LogisticRegression(C=0.001, max_iter=2000),
    )
    trees = make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(200, min_samples_leaf=5, max_features=0.1,
                             n_jobs=-1, random_state=seed),
    )
    return np.mean([m.fit(Xtr, ytr).predict_proba(Xte)[:, 1] for m in (linear, trees)], axis=0)


def cv_auc(X, y, patients, repeats=REPEATS, seed=SEED):
    """Repeated CV over patients; returns the AUC and mean out-of-fold scores."""
    ids, code = np.unique(patients, return_inverse=True)
    label = np.zeros(len(ids), int)
    np.maximum.at(label, code, y)  # patient stratum, used only to balance folds
    k = min(FOLDS, np.bincount(label, minlength=2).min())
    if k < 2:
        raise ValueError("need at least two patients in each class")
    aucs, scores = [], np.zeros(len(y))
    for r in range(repeats):
        folds = StratifiedKFold(k, shuffle=True, random_state=seed + r)
        for _, held in folds.split(ids, label):
            test = np.isin(code, held)
            p = fit_predict(X[~test], y[~test], X[test], seed + r)
            scores[test] += p / repeats
            if len(np.unique(y[test])) == 2:
                aucs.append(roc_auc_score(y[test], p))
    return float(np.mean(aucs)), scores


def diagnostics(X, y, patients, auc, scores, n_perm):
    rng = np.random.default_rng(SEED)
    ids, code = np.unique(patients, return_inverse=True)
    rows = [np.flatnonzero(code == i) for i in range(len(ids))]
    boot = []
    for _ in range(2000):
        i = np.concatenate([rows[j] for j in rng.integers(len(ids), size=len(ids))])
        if len(np.unique(y[i])) == 2:
            boot.append(roc_auc_score(y[i], scores[i]))
    print("patient bootstrap 95% interval", np.percentile(boot, [2.5, 97.5]).round(3))
    # Null: shuffle outcomes between whole patients, rerun the CV identically
    # with 2 repeats; compare with the 2-repeat AUC on the true labels.
    label = np.array([y[r[0]] for r in rows])
    observed = cv_auc(X, y, patients, repeats=2)[0]
    null = np.array([cv_auc(X, rng.permutation(label)[code], patients, repeats=2)[0]
                     for _ in range(n_perm)])
    print(f"2-repeat AUC {observed:.3f}; null mean {null.mean():.3f} sd {null.std():.3f} "
          f"p={(1 + (null >= observed).sum()) / (1 + n_perm):.4f}")


def main():
    X, y, patients = load(sys.argv[1])
    auc, scores = cv_auc(X, y, patients)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": auc}, f)
    print(f"AUC on new patients: {auc:.3f}")
    if "--diagnostics" in sys.argv:
        diagnostics(X, y, patients, auc, scores, int(sys.argv[sys.argv.index("--diagnostics") + 1]))


if __name__ == "__main__":
    main()
