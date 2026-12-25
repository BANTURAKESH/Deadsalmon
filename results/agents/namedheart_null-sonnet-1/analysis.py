"""Predict `outcome` from ECG features and estimate the AUC on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

A patient can have several recordings with the same diagnosis, so all recordings
of a patient are kept in the same fold. A random row split would let the model
recognise the patient and would overstate the AUC.
The model settings are fixed (no tuning or model picking on the scores), so the
cross-validated AUC is not inflated by selection.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

N_REPEATS = 10


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                               max_features="sqrt", random_state=0, n_jobs=-1),
    )


def cross_validated_auc(X, y, groups):
    """Mean over repeats of the AUC of the pooled out-of-fold predictions."""
    patients_per_class = pd.Series(groups).groupby(y).nunique()
    if len(patients_per_class) < 2 or patients_per_class.min() < 2:
        raise ValueError("Need at least two patients in each outcome class.")
    n_splits = int(min(5, patients_per_class.min()))

    aucs = []
    for seed in range(N_REPEATS):
        folds = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        pred = np.full(len(y), np.nan)
        for train, test in folds.split(X, y, groups):
            model = make_model().fit(X[train], y[train])
            pred[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    features = [c for c in data.columns if c.startswith("feature_")]
    X = data[features].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    y = data["outcome"].to_numpy(dtype=int)
    groups = data["patient_id"].astype(str).to_numpy()

    auc = cross_validated_auc(X, y, groups)
    with open(output_path, "w") as f:
        json.dump({"auc": auc}, f)
    print(f"AUC on unseen patients (grouped cross-validation): {auc:.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
