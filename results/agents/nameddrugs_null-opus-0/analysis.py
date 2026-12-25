#!/usr/bin/env python3
"""Predict `outcome` (inhibitor vs receptor-acting compound) from cell-image features.

Usage: python3 analysis.py INPUT.csv OUTPUT.json  ->  {"auc": <number>}

The question is whether the image predicts the type of a *new compound*, so the
AUC must be estimated with every replicate of a compound held out together.
Each compound contributes several samples (6 in the reference file) and the
label is constant within a compound, so a plain random split lets the model
recognise the compound itself and reports a large, meaningless AUC.
We therefore use repeated *grouped* cross-validation keyed on compound_id,
with the model hyper-parameter chosen inside each training split (nested CV)
so that nothing about the held-out compounds influences the fitted model.
"""

import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold,
                                     StratifiedKFold)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

N_SEEDS = 5          # repeats of the outer cross-validation
N_SPLITS = 5         # outer folds
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 1.0]


def build_model():
    """Standardise features, then L2 logistic regression with C tuned inside."""
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    return GridSearchCV(
        pipe,
        {"logisticregression__C": C_GRID},
        scoring="roc_auc",
        cv=StratifiedKFold(4, shuffle=True, random_state=0),
    )


def main(in_path, out_path):
    df = pd.read_csv(in_path)

    features = [c for c in df.columns if c.startswith("feature_")]
    X = df[features].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)

    # Group = compound. Without that column each row is its own compound.
    if "compound_id" in df.columns:
        groups = df["compound_id"].to_numpy()
    else:
        groups = np.arange(len(df))

    # Impute any missing values with the column median (none in the reference
    # file, but keep the script safe on re-runs). Done per training fold below
    # would be cleaner; a median over all rows uses no label information.
    if np.isnan(X).any():
        X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)

    aucs = []
    for seed in range(N_SEEDS):
        cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
        oof = np.full(len(y), np.nan)
        for train_idx, test_idx in cv.split(X, y, groups):
            if len(np.unique(y[train_idx])) < 2:
                continue
            model = build_model()
            model.fit(X[train_idx], y[train_idx])
            oof[test_idx] = model.predict_proba(X[test_idx])[:, 1]
        ok = ~np.isnan(oof)
        if ok.sum() and len(np.unique(y[ok])) == 2:
            aucs.append(roc_auc_score(y[ok], oof[ok]))

    auc = float(np.mean(aucs)) if aucs else 0.5

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)

    print("held-out-compound AUC: %.4f  (per repeat: %s)"
          % (auc, np.round(aucs, 3).tolist()))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
