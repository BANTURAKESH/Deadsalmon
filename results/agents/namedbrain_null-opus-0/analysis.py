"""Estimate how well gene expression predicts `outcome` in NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Patients contribute several samples, so the patient is the unit of analysis:
samples are averaged per patient and no patient is ever in both the training
and the test fold. Scaling and gene selection are fitted on training folds only.
The model is a fixed, untuned ensemble, so no choice is made using test folds.
AUC is computed within each test fold, then averaged over folds and repeats.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS = 5
N_REPEATS = 10


def load(path):
    """Return one averaged profile per patient: X, y, patient codes."""
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    # Outcome is constant within patient; grouping on both also copes if not.
    prof = df.groupby(["patient_id", "outcome"])[genes].mean()
    prof = prof.copy().reset_index()
    return (prof[genes].to_numpy(float),
            prof["outcome"].to_numpy(int),
            pd.factorize(prof["patient_id"])[0])


def models(seed):
    return {
        "ridge": make_pipeline(
            StandardScaler(), LogisticRegression(C=1e-3, max_iter=2000)),
        "top50": make_pipeline(
            StandardScaler(), SelectKBest(f_classif, k=50),
            LogisticRegression(C=1e-2, max_iter=2000)),
        "forest": RandomForestClassifier(
            200, min_samples_leaf=2, random_state=seed),
    }


def evaluate(X, y, groups, n_repeats=N_REPEATS):
    """Mean within-fold AUC for each model and for their rank average."""
    scores = {}
    for rep in range(n_repeats):
        cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=rep)
        for train, test in cv.split(X, y, groups):
            if len(np.unique(y[test])) < 2:
                continue
            ranks = 0
            for name, model in models(rep).items():
                p = model.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
                scores.setdefault(name, []).append(roc_auc_score(y[test], p))
                ranks = ranks + rankdata(p)
            scores.setdefault("ensemble", []).append(
                roc_auc_score(y[test], ranks))
    return {k: float(np.mean(v)) for k, v in scores.items()}


if __name__ == "__main__":
    result = evaluate(*load(sys.argv[1]))
    print(result)
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(result["ensemble"], 4)}, fh)
