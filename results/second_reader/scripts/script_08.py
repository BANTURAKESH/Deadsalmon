"""Estimate how well blood-chemistry features predict `outcome`.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Zero values mean "not detected", so they are treated as missing.
* Model: median imputation -> standardization -> L2 logistic regression (C=0.01).
  Every preprocessing step is fitted inside the training folds only, so no
  information from held-out people leaks into the model.
* AUC estimate: repeated stratified 5-fold cross-validation (5 repeats, fixed
  seed). For each repeat the out-of-fold predictions for all samples are pooled
  into one AUC; the reported number is the mean over repeats.
* Writes {"auc": <number>} to OUTPUT.json.
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20240601
N_SPLITS = 5
N_REPEATS = 5
C_REG = 0.01


def load(path):
    df = pd.read_csv(path)
    y = df["outcome"].astype(int).to_numpy()
    feature_cols = [c for c in df.columns if c not in ("sample_id", "outcome")]
    X = np.array(df[feature_cols].apply(pd.to_numeric, errors="coerce"), dtype=float)
    X[X == 0] = np.nan  # 0 = not detected -> missing
    return X, y


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def cv_auc(X, y):
    splitter = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
    )
    per_repeat = []
    oof = np.zeros((N_REPEATS, len(y)))
    for i, (tr, te) in enumerate(splitter.split(X, y)):
        rep = i // N_SPLITS
        model = make_model().fit(X[tr], y[tr])
        oof[rep, te] = model.predict_proba(X[te])[:, 1]
    for rep in range(N_REPEATS):
        per_repeat.append(roc_auc_score(y, oof[rep]))
    return float(np.mean(per_repeat))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]
    X, y = load(in_path)
    auc = cv_auc(X, y)
    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print("cross-validated AUC: %.4f" % auc)


if __name__ == "__main__":
    main()
