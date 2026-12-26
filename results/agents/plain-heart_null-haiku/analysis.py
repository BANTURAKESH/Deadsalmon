"""ECG -> heart condition classifier.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Reads a CSV with columns `sample_id`, `outcome` (0/1) and feature columns
(every other column is treated as a feature). Estimates how well the model
would rank new patients by repeated stratified 5-fold cross-validation
(out-of-fold AUC, averaged over folds and repeats). Imputation and scaling
are fit inside each training fold, so no test-fold information leaks into
training. Writes {"auc": <estimate>} to OUTPUT.json.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")

SEED = 0
N_SPLITS = 5
N_REPEATS = 5
N_TREES = 500


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),  # keeps missing values from breaking the fit
        RandomForestClassifier(
            n_estimators=N_TREES,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
    )


def load(path):
    df = pd.read_csv(path)
    y = df["outcome"].astype(int).to_numpy()
    feature_cols = [c for c in df.columns if c not in ("sample_id", "outcome")]
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().any()]  # drop columns that are entirely missing
    return X, y


def cv_auc(X, y):
    n_splits = min(N_SPLITS, int(np.bincount(y).min()))
    if n_splits < 2:
        raise ValueError("Need at least 2 patients in each outcome class for cross-validation.")
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=N_REPEATS, random_state=SEED)
    fold_aucs = []
    for train, test in cv.split(X, y):
        model = make_model().fit(X.iloc[train], y[train])
        proba = model.predict_proba(X.iloc[test])[:, 1]
        fold_aucs.append(roc_auc_score(y[test], proba))
    return float(np.mean(fold_aucs)), float(np.std(fold_aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    X, y = load(in_path)
    auc, sd = cv_auc(X, y)

    # Final classifier fit on all patients (used for deployment, not for the AUC estimate).
    final_model = make_model().fit(X, y)
    train_auc = roc_auc_score(y, final_model.predict_proba(X)[:, 1])
    print(f"patients={len(y)} positives={int(y.sum())} features={X.shape[1]}")
    print(f"cross-validated AUC={auc:.3f} (fold sd {sd:.3f}); in-sample AUC={train_auc:.3f} (optimistic)")

    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
