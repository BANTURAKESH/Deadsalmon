"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the sample-level AUC for predicting `outcome` in NEW patients.
Each patient has several samples, so every split (outer and inner) keeps all of a
patient's samples together. Gene selection, scaling and tuning are fitted on
training patients only (nested cross-validation).
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MAX_REPEATS = 10
TIME_BUDGET = 40  # seconds; fewer repeats are run on large or slow inputs


def n_folds(y, groups):
    """Up to 5 folds, limited by the number of patients in the rarer class."""
    k = min(5, min(len(np.unique(groups[y == c])) for c in (0, 1)))
    if k < 2:
        raise ValueError("Need at least 2 patients in each outcome class")
    return k


def main(input_path, output_path):
    start = time.time()
    data = pd.read_csv(input_path)
    genes = [c for c in data.columns if c.startswith("gene_")]
    X = data[genes].to_numpy(float)
    y = data["outcome"].to_numpy(int)
    groups = data["patient_id"].astype(str).to_numpy()

    model = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("select", SelectKBest(f_classif)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000)),
    ])
    grid = {
        "select__k": [k for k in (5, 10, 20, 50, 200) if k < len(genes)] + ["all"],
        "clf__C": [0.01, 0.1, 1.0],
    }

    aucs = []
    for seed in range(MAX_REPEATS):
        outer = StratifiedGroupKFold(n_folds(y, groups), shuffle=True, random_state=seed)
        pred = np.zeros(len(y))
        for train, test in outer.split(X, y, groups):
            y_tr, g_tr = y[train], groups[train]
            inner = StratifiedGroupKFold(n_folds(y_tr, g_tr), shuffle=True, random_state=seed)
            search = GridSearchCV(model, grid, scoring="neg_log_loss", cv=inner)
            search.fit(X[train], y_tr, groups=g_tr)
            pred[test] = search.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))
        elapsed = time.time() - start
        if elapsed * (seed + 2) / (seed + 1) > TIME_BUDGET:
            break

    auc = float(np.mean(aucs))
    print(f"AUC {auc:.3f} (range over {len(aucs)} repeats: {min(aucs):.3f}-{max(aucs):.3f})")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
