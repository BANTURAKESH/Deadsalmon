"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` from gene expression on NEW patients.

- Patients give several samples, and samples from one person look alike. All of a
  patient's samples therefore stay in the same fold, so the model cannot score
  well just by recognising a person it has already seen.
- Every data-dependent step (imputation, gene selection, scaling) is fitted on the
  training folds only.
- The model is fixed in advance (no picking the best of several on the test folds):
  the average of three learners covering diffuse, sparse and non-linear signals.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

N_SPLITS, N_REPEATS = 5, 10


def fit_predict(Xtr, ytr, wtr, Xte, seed):
    """Average predicted probability of the three learners."""
    scaler = StandardScaler().fit(Xtr)
    Ztr, Zte = scaler.transform(Xtr), scaler.transform(Xte)

    dense = LogisticRegression(C=0.001, max_iter=5000)
    dense.fit(Ztr, ytr, sample_weight=wtr)

    select = SelectKBest(f_classif, k=min(50, Xtr.shape[1])).fit(Ztr, ytr)
    sparse = LogisticRegression(C=0.01, max_iter=5000)
    sparse.fit(select.transform(Ztr), ytr, sample_weight=wtr)

    forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                    max_features="sqrt", random_state=seed, n_jobs=1)
    forest.fit(Xtr, ytr, sample_weight=wtr)

    return (dense.predict_proba(Zte)[:, 1]
            + sparse.predict_proba(select.transform(Zte))[:, 1]
            + forest.predict_proba(Xte)[:, 1]) / 3


def estimate_auc(X, y, groups, n_repeats=N_REPEATS):
    # Each patient has total weight 1, however many visits they had.
    weights = 1.0 / np.bincount(groups)[groups]
    aucs = []
    for seed in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        pred = np.full(len(y), np.nan)
        for train, test in cv.split(X, y, groups):
            imputer = SimpleImputer(keep_empty_features=True).fit(X[train])
            pred[test] = fit_predict(imputer.transform(X[train]), y[train], weights[train],
                                     imputer.transform(X[test]), seed)
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def load(path):
    data = pd.read_csv(path)
    data = data[data["outcome"].notna()].reset_index(drop=True)
    X = data.filter(regex=r"^gene_").to_numpy(dtype=float)
    y = data["outcome"].to_numpy(dtype=int)
    groups = pd.factorize(data["patient_id"])[0]
    # A missing patient_id is treated as a separate patient.
    missing = groups < 0
    groups[missing] = groups.max() + 1 + np.arange(missing.sum())
    return X, y, groups


def main(input_path, output_path):
    auc = estimate_auc(*load(input_path))
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
