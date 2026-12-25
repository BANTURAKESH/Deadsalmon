"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` from gene expression in NEW patients.
Each patient gives several samples whose expression profiles resemble each other,
so all samples of a patient are kept in the same cross-validation fold. Splitting
by sample lets the model recognise patients and badly inflates the AUC.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPEATS = 10


def models(n_genes):
    """Fixed in advance and averaged, so no model is picked on test performance.
    Gene selection sits inside the pipeline: it only sees the training patients."""
    out = []
    for k, c in ((20, 0.01), (200, 0.003), (n_genes, 0.001)):
        out.append(make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            SelectKBest(f_classif, k=min(k, n_genes)),
            StandardScaler(),
            LogisticRegression(C=c, max_iter=5000),
        ))
    return out


def cv_auc(X, y, groups, repeats=REPEATS):
    """Mean out-of-fold AUC over repeated patient-grouped cross-validation."""
    patients_per_class = [len(np.unique(groups[y == v])) for v in (0, 1)]
    n_splits = min(5, *patients_per_class)
    if n_splits < 2:
        raise ValueError("need at least 2 patients in each outcome class")
    aucs = []
    for seed in range(repeats):
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        pred = np.zeros(len(y))
        for train, test in cv.split(X, y, groups):
            fitted = [m.fit(X[train], y[train]) for m in models(X.shape[1])]
            pred[test] = np.mean([m.predict_proba(X[test])[:, 1] for m in fitted], axis=0)
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def load(path):
    d = pd.read_csv(path, dtype={"patient_id": str})
    d = d.dropna(subset=["outcome"])
    if d["patient_id"].isna().any():
        raise ValueError("patient_id is missing for some samples")
    X = d.filter(regex=r"^gene_").to_numpy(float)
    return X, d["outcome"].to_numpy(int), d["patient_id"].to_numpy(str)


def main(input_path, output_path):
    auc = cv_auc(*load(input_path))
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"patient-grouped cross-validated AUC: {auc:.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
