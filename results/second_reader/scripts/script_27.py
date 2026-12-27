"""Exploratory cell-level AUC. Patient IDs are unavailable for grouped validation."""

import json
import sys

import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.svm import SVC


def main(source, destination):
    cells = pd.read_csv(source)
    expression = cells.filter(regex=r"^gene_[0-9]+$").to_numpy(dtype=float)
    outcome = cells["outcome"].to_numpy()

    # Use the supplied log expression values directly. Each fold fits its own
    # classifier and ranks held-out cells using the signed decision scores.
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=17)
    scores = cross_val_score(
        SVC(kernel="linear", C=0.001), expression, outcome,
        cv=folds, scoring="roc_auc", error_score="raise",
    )
    with open(destination, "w", encoding="utf-8") as output:
        json.dump({"auc": float(scores.mean())}, output, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
