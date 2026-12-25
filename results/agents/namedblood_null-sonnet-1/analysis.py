"""Predict `outcome` from gene expression and estimate AUC on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Patients contribute several samples that resemble each other, so all samples of
a patient are always kept in the same fold. The number of genes used is chosen by
an inner cross-validation on the training patients only (nested CV), and all
preprocessing and gene selection are fitted on training data only.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS = 10
GENE_COUNTS = [10, 50, 200]  # plus "all"


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    groups = df["patient_id"].astype(str).to_numpy()

    patients_per_class = [len(np.unique(groups[y == k])) for k in (0, 1)]
    n_splits = min(5, *patients_per_class)
    if n_splits < 2:
        raise ValueError("Need at least 2 patients in each outcome class.")

    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        SelectKBest(),
        StandardScaler(),
        LogisticRegression(max_iter=5000),
    )
    # Fewer genes need less shrinkage, so C is paired with the gene count.
    grid = [{"selectkbest__k": [k], "logisticregression__C": [c]}
            for k, c in zip(GENE_COUNTS + ["all"], [0.1, 0.03, 0.01, 0.001])
            if k == "all" or k < len(genes)]

    aucs = []
    for seed in range(N_REPEATS):
        outer = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        pred = np.full(len(y), np.nan)
        for train, test in outer.split(X, y, groups):
            n_inner = min(4, *[len(np.unique(groups[train][y[train] == k]))
                               for k in (0, 1)])
            if n_inner >= 2:
                inner = StratifiedGroupKFold(n_inner, shuffle=True, random_state=seed)
                model = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner)
                model.fit(X[train], y[train], groups=groups[train])
            else:  # too few patients to tune: use all genes
                model = pipe.set_params(selectkbest__k="all", logisticregression__C=0.001)
                model.fit(X[train], y[train])
            pred[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))

    with open(output_path, "w") as f:
        json.dump({"auc": float(np.mean(aucs))}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
