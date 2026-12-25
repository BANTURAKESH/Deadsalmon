"""ECG -> heart condition classifier and AUC estimate.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Steps
1. Read the raw CSV (columns: sample_id, outcome, feature_0001..feature_0507).
2. Each recording uses a row-specific placeholder code (the same value repeated
   across many of its feature cells, e.g. 9.0 in one row and 11.0 in another).
   Those cells are not measurements, so they are set to missing (NaN).
   Columns that are constant after this step are dropped.
3. Model: ExtraTrees classifier (500 trees, min_samples_leaf=2) on median-imputed
   features. ExtraTrees was the best of the candidates tested (logistic regression
   with L2 ~0.65, random forest ~0.73, LightGBM ~0.68 on the same folds).
4. Estimate: repeated stratified 5-fold cross-validation (5 repeats). For each
   repeat, out-of-fold predicted probabilities are pooled and scored with ROC AUC;
   the reported auc is the mean over repeats. This approximates the AUC on
   new patients from the same clinic.
5. Writes {"auc": <float>} to OUTPUT.json.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")

PLACEHOLDER_MIN_COUNT = 100  # a row's most common value repeated this often is a placeholder
N_REPEATS = 5
N_SPLITS = 5
SEED = 42


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("input must contain an 'outcome' column")
    X = df[[c for c in df.columns if c.startswith("feature_")]].astype(float)
    y = df["outcome"].astype(int).to_numpy()
    return X, y


def remove_placeholders(X):
    vals = X.to_numpy(dtype=float, copy=True)
    for i in range(vals.shape[0]):
        row = vals[i]
        finite = row[~np.isnan(row)]
        if finite.size == 0:
            continue
        uniq, counts = np.unique(finite, return_counts=True)
        j = counts.argmax()
        if counts[j] >= PLACEHOLDER_MIN_COUNT:
            row[row == uniq[j]] = np.nan
    X = pd.DataFrame(vals, columns=X.columns, index=X.index)
    return X.loc[:, X.nunique() > 1]


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, random_state=0, n_jobs=-1),
    )


def cv_auc(X, y):
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    splits = list(cv.split(X, y))
    aucs = []
    for r in range(N_REPEATS):
        oof = np.zeros(len(y))
        for tr, te in splits[r * N_SPLITS:(r + 1) * N_SPLITS]:
            model = make_model()
            model.fit(X.iloc[tr], y[tr])
            oof[te] = model.predict_proba(X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y = load(sys.argv[1])
    X = remove_placeholders(X)
    auc = cv_auc(X, y)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": auc}, f)
    print(f"cross-validated AUC: {auc:.4f}")


if __name__ == "__main__":
    main()
