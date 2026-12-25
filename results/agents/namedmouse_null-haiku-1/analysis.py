"""Predict the genetic condition (outcome) from brain-tissue protein levels.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Each mouse contributes many rows (repeated measurements) that share one outcome,
so the unit of analysis is the mouse. Models are evaluated with cross-validation
that holds out whole mice, and the AUC is computed at the mouse level: each
held-out mouse gets the mean predicted probability over its rows. This is the
estimate of how well the classifier would rank new mice.

Output JSON: {"auc": <mean mouse-level out-of-fold AUC over repeated grouped CV>}
"""

import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

N_REPEATS = 10
N_SPLITS = 5
RANDOM_STATE = 0


def load(path):
    df = pd.read_csv(path)
    feats = sorted(c for c in df.columns if c.startswith("feature_"))
    if "mouse_id" not in df.columns or "outcome" not in df.columns or not feats:
        raise ValueError("input must contain mouse_id, outcome and feature_* columns")
    # Protein levels are positive and right-skewed; log-transform before modelling.
    X = np.log(np.clip(df[feats].to_numpy(dtype=float), 1e-9, None))
    y = df["outcome"].to_numpy(dtype=int)
    groups = df["mouse_id"].to_numpy()
    return X, y, groups


def make_model():
    # Extra-trees with median imputation performed best of the candidates tried
    # (logistic regression, random forest, extra trees; see report.json summary).
    # The imputer is fit inside each training fold, so nothing leaks from held-out mice.
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3,
                             random_state=RANDOM_STATE, n_jobs=-1),
    )


def mouse_level_auc(groups, y, scores):
    frame = pd.DataFrame({"g": groups, "y": y, "p": scores})
    per_mouse = frame.groupby("g").agg(y=("y", "first"), p=("p", "mean"))
    return roc_auc_score(per_mouse["y"], per_mouse["p"])


def grouped_cv_auc(X, y, groups, make=make_model, n_repeats=N_REPEATS):
    """Mean mouse-level AUC over repeated mouse-grouped stratified K-fold CV."""
    n_mice_per_class = pd.Series(groups).groupby(y).nunique().min()
    n_splits = int(min(N_SPLITS, n_mice_per_class))
    if n_splits < 2:
        raise ValueError("need at least 2 mice of each outcome for cross-validation")
    aucs = []
    for rep in range(n_repeats):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                        random_state=RANDOM_STATE + rep)
        oof = np.zeros(len(y))
        for tr, te in splitter.split(X, y, groups):
            model = make().fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(mouse_level_auc(groups, y, oof))
    return float(np.mean(aucs)), float(np.std(aucs))


def main(argv):
    if len(argv) != 3:
        sys.stderr.write("usage: python3 analysis.py INPUT.csv OUTPUT.json\n")
        return 2
    warnings.filterwarnings("ignore")
    X, y, groups = load(argv[1])
    auc, sd = grouped_cv_auc(X, y, groups)
    sys.stderr.write("mouse-level CV AUC %.3f (sd across CV repeats %.3f)\n" % (auc, sd))
    with open(argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
