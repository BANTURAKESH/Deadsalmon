#!/usr/bin/env python3
"""Patient-held-out cross-validated AUC for acoustic features."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate(path):
    data = pd.read_csv(path)
    feature_cols = [c for c in data.columns if c.startswith("feature_")]
    if not feature_cols or "outcome" not in data or "patient_id" not in data:
        raise ValueError("CSV must contain outcome, patient_id, and feature_* columns")
    X = data[feature_cols].replace([np.inf, -np.inf], np.nan)
    y = data["outcome"].to_numpy()
    groups = data["patient_id"].astype(str).to_numpy()
    # Repeated recordings from a patient must remain in the same fold. Averaging
    # their held-out scores gives the target patient-level discrimination.
    scores = np.zeros(len(data), dtype=float)
    seeds = (11, 29, 47)
    for seed in seeds:
        pred = np.zeros(len(data), dtype=float)
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for train, test in cv.split(X, y, groups):
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=0.01, solver="liblinear", max_iter=500),
            )
            model.fit(X.iloc[train], y[train])
            pred[test] = model.predict_proba(X.iloc[test])[:, 1]
        scores += pred / len(seeds)
    patient = pd.DataFrame({"patient": groups, "y": y, "score": scores}).groupby("patient", sort=False).agg(y=("y", "first"), score=("score", "mean"))
    return float(roc_auc_score(patient["y"], patient["score"]))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    result = {"auc": estimate(sys.argv[1])}
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(result, f)
        f.write("\n")
