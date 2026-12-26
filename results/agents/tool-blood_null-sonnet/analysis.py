"""Estimate the AUC for predicting `outcome` from gene expression in NEW people.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no person identifier, but several samples can come from the same person.
If those are split between training and test data, the model can recognise the person
instead of the disease. So the likely repeats are inferred from the expression values
(never from the outcome) and each inferred person is kept within one fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS = 10


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    X = data.filter(regex=r"^gene_").to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    X_filled = SimpleImputer(strategy="median").fit_transform(X)  # for grouping only
    groups = np.asarray(find_groups(X_filled).groups)

    # Each class needs to be spread over the folds by whole groups.
    groups_per_class = [len(np.unique(groups[y == c])) for c in np.unique(y)]
    n_splits = min(5, *groups_per_class)

    aucs = []
    for seed in range(N_REPEATS):
        pred = np.zeros(len(y))
        folds = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        for train, test in folds.split(X, y, groups):
            # Fixed, strongly regularised model on all genes: nothing is selected or tuned.
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=0.001, max_iter=5000),
            )
            model.fit(X[train], y[train])
            pred[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))

    result = {"auc": round(float(np.mean(aucs)), 4)}
    with open(output_path, "w") as f:
        json.dump(result, f)
    print(
        f"{len(y)} samples, {len(np.unique(groups))} inferred people; "
        f"AUC {result['auc']:.3f} (range over splits {min(aucs):.3f}-{max(aucs):.3f})"
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
