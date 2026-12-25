"""Gene-expression classifier for `outcome`, with an honest AUC estimate.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Model: median imputation -> standardisation -> L2 logistic regression.
The regularisation strength C is chosen by an inner 5-fold CV inside each
outer fold, so the reported AUC is an out-of-sample estimate for new
patients, not the score of a model tuned on the same samples it is scored on.
The outer CV is repeated with several shuffles and the AUCs are averaged.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C_GRID = [0.001, 0.01, 0.1, 1, 10]
OUTER_REPEATS = 5
N_FOLDS = 5


def make_model_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=5000),
    )


def nested_cv_auc(X, y, seed):
    """One repeat of outer CV; returns pooled out-of-fold AUC."""
    outer = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in outer.split(X, y):
        search = GridSearchCV(
            make_model_pipeline(),
            {"logisticregression__C": C_GRID},
            cv=StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed + 1000),
            scoring="roc_auc",
        )
        search.fit(X[tr], y[tr])
        oof[te] = search.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    df = pd.read_csv(in_path)
    y = df["outcome"].astype(int).to_numpy()
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    X = df[gene_cols].astype(float).to_numpy()

    aucs = [nested_cv_auc(X, y, seed=s) for s in range(OUTER_REPEATS)]
    auc = float(np.mean(aucs))

    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
