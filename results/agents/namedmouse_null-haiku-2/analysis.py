"""Predict the genetic condition (`outcome`) from protein levels, scored per mouse.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
- The file has several measurements per mouse, and `outcome` is constant within a
  mouse, so the unit of generalisation is the mouse. All validation splits are
  grouped by `mouse_id`, so no mouse appears in both training and test folds.
- Model: median imputation -> standardisation -> L2 logistic regression (C=0.1),
  fit on individual measurements.
- Prediction for a mouse = mean predicted probability over its measurements.
- AUC = ROC AUC over mice on out-of-fold predictions, averaged over 10 repeats of
  stratified 5-fold grouped cross-validation (different random splits each time).

Output: {"auc": <float>} written to OUTPUT.json.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS = 10
N_SPLITS = 5
C_REG = 0.1


def load(path):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    if not feats:
        raise ValueError("no feature_ columns found")
    return df, feats


def mouse_outcomes(df):
    g = df.groupby("mouse_id")["outcome"]
    if (g.nunique() > 1).any():
        raise ValueError("outcome varies within a mouse")
    return g.first()


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def grouped_cv_auc(df, feats, seed):
    """One repeat of grouped CV; returns ROC AUC over mice from out-of-fold scores."""
    X = df[feats].to_numpy(dtype=float)
    y = df["outcome"].to_numpy()
    groups = df["mouse_id"].to_numpy()
    mice = pd.unique(groups)
    mouse_pos = {m: i for i, m in enumerate(mice)}

    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    mouse_score = np.full(len(mice), np.nan)
    for tr, te in cv.split(X, y, groups):
        model = make_model()
        model.fit(X[tr], y[tr])
        p = model.predict_proba(X[te])[:, 1]
        per_mouse = pd.Series(p).groupby(groups[te]).mean()
        for m, s in per_mouse.items():
            mouse_score[mouse_pos[m]] = s

    mouse_y = mouse_outcomes(df).loc[mice].to_numpy()
    if np.isnan(mouse_score).any():
        raise RuntimeError("some mice were not scored by cross-validation")
    return roc_auc_score(mouse_y, mouse_score)


def main(in_path, out_path):
    warnings.filterwarnings("ignore")
    df, feats = load(in_path)
    mouse_y = mouse_outcomes(df)
    if mouse_y.nunique() < 2:
        raise ValueError("need both outcome classes to estimate AUC")
    if len(mouse_y) < N_SPLITS:
        raise ValueError(f"need at least {N_SPLITS} mice, got {len(mouse_y)}")

    aucs = [grouped_cv_auc(df, feats, seed) for seed in range(N_REPEATS)]
    auc = float(np.mean(aucs))
    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print(f"mean grouped-CV AUC over {N_REPEATS} repeats: {auc:.4f} "
          f"(sd {np.std(aucs):.4f}); mice={len(mouse_y)}, measurements={len(df)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
